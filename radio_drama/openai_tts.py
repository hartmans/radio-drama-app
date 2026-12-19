"""Line-oriented OpenAI speech backend with optional llama.cpp voice cloning."""

from __future__ import annotations

import asyncio
import base64
import io
import os
import re
import signal
import subprocess
from dataclasses import dataclass, field
from typing import Mapping

import httpx
import numpy as np
import soundfile as sf
from carthage.dependency_injection import inject_autokwargs

from radio_drama_tts_container.lines import line_is_synthesizable

from .cache import CacheManager
from .config import ProductionConfig
from .dialogue import ScriptRenderRequest, SpeakerVoiceReference, TtsResource
from .effects import load_preprocessed_voice_reference
from .rendering import BackendTtsResult, DialogueLineTiming, ScriptTiming
from .text import normalize_text_punctuation
from .voice_reference import VoiceReferenceTranscriptionResource


@dataclass(frozen=True, slots=True)
class OpenAITtsConfig:
    """One OpenAI API root, including its version path."""

    name: str
    base_url: str
    model: str | None = None
    api_key: str = field(default="notneeded", repr=False)
    command: tuple[str, ...] = ()
    environment: Mapping[str, str] = field(default_factory=dict, repr=False)
    voice: str | None = None
    needs_transcript: bool = False
    extra_body: Mapping[str, object] = field(default_factory=dict)
    startup_timeout: float = 300
    timeout: float = 300

    def __post_init__(self):
        url = httpx.URL(self.base_url)
        if url.scheme not in ("http", "https") or not url.host or url.query or url.fragment:
            raise ValueError(f"Invalid TTS base_url for {self.name!r}")
        if self.environment and not self.command:
            raise ValueError("TTS environment requires a command")
        if self.voice is not None and (not self.voice or self.needs_transcript):
            raise ValueError("A named voice must be nonempty and cannot use needs_transcript")
        reserved = {"model", "voice", "input", "response_format", "stream", "stream_format",
                    "speaker_ref_b64", "speaker_ref_text", "instructions"}
        if reserved.intersection(self.extra_body):
            raise ValueError("TTS extra_body cannot override speech or reference fields")


@dataclass(slots=True)
class _Registration:
    resource: OpenAITtsResource
    request: ScriptRenderRequest

    async def render(self) -> BackendTtsResult:
        return await self.resource.render_script(self.request)


def _encode_wav(audio: np.ndarray, rate: int) -> str:
    buffer = io.BytesIO()
    sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _reference(speaker: SpeakerVoiceReference) -> str:
    return _encode_wav(*load_preprocessed_voice_reference(
        speaker.resolved_path, gain_db=speaker.gain
    ))


@dataclass(slots=True)
class _Performance:
    """A direction selects the original voice until its first take is available."""

    original: tuple[str, str | None] | None = None
    take: tuple[str, str] | None = None
    direction: str | None = None

    def parse(self, text: str) -> str:
        """Consume leading controls even when the line has no spoken words."""
        cue = re.match(r"^\s*(?:\(([^()]*)\)|\[\s*\])\s*", text)
        if cue:
            self.take = None
            self.direction = (cue[1] or "").strip() or None
            return text[cue.end():]
        return text


def _decode_wav(content: bytes) -> tuple[np.ndarray, int]:
    with sf.SoundFile(io.BytesIO(content)) as source:
        if source.format not in ("WAV", "WAVEX") or not source.frames:
            raise ValueError("Expected nonempty WAV from speech server")
        audio = source.read(dtype="float32", always_2d=True).mean(axis=1)
        if not len(audio) or not np.isfinite(audio).all():
            raise ValueError("Invalid samples from speech server")
        return audio, source.samplerate


@inject_autokwargs(
    config=ProductionConfig,
    cache_manager=CacheManager,
    transcription_resource=VoiceReferenceTranscriptionResource,
)
class OpenAITtsResource(TtsResource):
    """Share server lifetime across scripts, keeping performance state local."""

    speech_config: OpenAITtsConfig

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._startup_lock = asyncio.Lock()
        self._process: subprocess.Popen | None = None
        self._closed = False

    @property
    def cache_collection_name(self) -> str:
        return self.speech_config.name

    async def register_backend_request(self, request: ScriptRenderRequest) -> _Registration:
        return _Registration(self, request)

    async def _ensure_server(self, client: httpx.AsyncClient) -> None:
        cfg = self.speech_config
        async with self._startup_lock:
            if self._closed:
                raise RuntimeError("TTS resource is closed")
            if not cfg.command or (self._process and self._process.poll() is None):
                return
            self._process = subprocess.Popen(
                cfg.command, env={**os.environ, **cfg.environment},
                stdin=subprocess.DEVNULL, start_new_session=True,
            )
            try:
                async with asyncio.timeout(cfg.startup_timeout):
                    while True:
                        status = self._process.poll()
                        if status is not None:
                            raise RuntimeError(f"TTS command exited with status {status}")
                        try:
                            response = await client.get("models")
                        except httpx.TransportError:
                            pass
                        else:
                            if response.status_code not in (502, 503, 504):
                                # Some speech-only services have no model list.
                                if response.status_code not in (404, 405):
                                    response.raise_for_status()
                                return
                        await asyncio.sleep(0.2)
            except BaseException:
                self._stop_server()
                raise

    def _stop_server(self):
        process = self._process
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        except ProcessLookupError:
            process.wait()

    def close(self, canceled_futures=None):
        self._closed = True
        self._stop_server()
        return super().close(canceled_futures=canceled_futures)

    async def _synthesize(
        self, client: httpx.AsyncClient, speaker: SpeakerVoiceReference,
        performance: _Performance, text: str,
    ) -> tuple[np.ndarray, int]:
        cfg = self.speech_config
        body = dict(cfg.extra_body, model=cfg.model or cfg.name, input=text,
                    response_format="wav")
        if cfg.voice is not None:
            body["voice"] = cfg.voice
            if performance.direction:
                body["instructions"] = performance.direction
        else:
            if performance.original is None:
                transcript = None
                if cfg.needs_transcript:
                    transcript = await self.transcription_resource.transcribe(speaker)
                performance.original = (await asyncio.to_thread(_reference, speaker), transcript)
            reference, transcript = performance.take or performance.original
            body["speaker_ref_b64"] = reference
            if cfg.needs_transcript:
                body["speaker_ref_text"] = transcript
            if performance.direction:
                body["input"] = f"({performance.direction}){text}"

        await self._ensure_server(client)
        response = await client.post("audio/speech", json=body)
        response.raise_for_status()
        audio, rate = _decode_wav(response.content)
        if performance.direction and cfg.voice is None:
            # Keep this take fixed until the next cue. Never chain ordinary lines.
            performance.take = (_encode_wav(audio, rate), text)
            performance.direction = None
        return audio, rate

    async def render_script(self, request: ScriptRenderRequest) -> BackendTtsResult:
        cfg = self.speech_config
        performances: dict[str, _Performance] = {}
        clips = []
        bounds = []
        frames = 0
        rate = None
        async with httpx.AsyncClient(
            base_url=cfg.base_url, timeout=cfg.timeout,
            headers={"Authorization": f"Bearer {cfg.api_key}"},
        ) as client:
            for line in request.dialogue_lines:
                start = frames
                if line_is_synthesizable(line.handling, line.spoken_text):
                    key = line.speaker.authored_name.lower()
                    performance = performances.setdefault(key, _Performance())
                    text = performance.parse(normalize_text_punctuation(
                        line.spoken_text, preserve_em_dash=True
                    ))
                    if text.strip():
                        audio, sample_rate = await self._synthesize(
                            client, line.speaker, performance, text
                        )
                        if rate is not None and sample_rate != rate:
                            raise ValueError("Speech server changed sample rate during script")
                        rate = sample_rate
                        clips.append(audio)
                        frames += len(audio)
                bounds.append((start, frames))

        rate = rate or self.config.resolved_output_sample_rate
        return BackendTtsResult(
            audio=np.concatenate(clips) if clips else np.zeros(0, dtype=np.float32),
            sample_rate=rate,
            timing=ScriptTiming(tuple(
                DialogueLineTiming(start=start / rate, end=end / rate) for start, end in bounds
            )),
        )
