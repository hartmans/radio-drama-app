"""Radio-drama proxy adapter for Fish Audio Drama 3 served by SGLang-Omni.

The Drama 3 model runs in a sibling ``sgl-omni serve`` process that this
container starts at boot; this module translates proxy render batches into
the server's non-streaming ``/v1/audio/speech/batch`` endpoint. One batch
item is one scene: its lines as a single multi-speaker text carrying
``<|speaker:N|>`` tags, plus one reference per distinct voice. The server's
continuous batching runs the scenes concurrently (capped by
``D3_MAX_RUNNING_REQUESTS``) and reuses its reference-encode cache for
repeated voices within a batch. Scenes come back as single WAV blobs, so the
adapter reports no native line spans; the host derives line timing by forced
alignment, as it does for moss-ttsd.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from radio_drama_tts_container import (
    SpeakerSlots,
    artifact_name,
    line_is_synthesizable,
    run_in_thread,
    run_server,
    write_pcm16_wav,
)


MODEL = os.environ.get("D3_MODEL", "fishaudio/drama-3")
BATCH_ENDPOINT = "/v1/audio/speech/batch"
HEALTH_ENDPOINT = "/health"
DEFAULT_SERVER_PORT = 8000
DEFAULT_BATCH_MAX_ITEMS = 1024
DEFAULT_STARTUP_TIMEOUT_SECONDS = 1800
DEFAULT_REQUEST_TIMEOUT_SECONDS = 3600
# The codec's native rate; used only for the empty-WAV placeholder of scenes
# that speak nothing. Real segments report their own rate in the WAV header.
DEFAULT_SAMPLE_RATE = 44_100
# Fish Audio's production serving numbers use temperature 1.0, top_p 0.9 and
# top_k 30 for non-streaming batches; a request top_k of 0 omits the field so
# the server's own default (no cap on the main token) applies.
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 0.9
DEFAULT_TOP_K = 30


def _environment_flag(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).lower() in {"1", "true", "yes", "on"}


def _optional_float(name: str, default: float) -> float | None:
    """An env-supplied float; the empty string selects the documented default."""
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def _optional_int(name: str, default: int) -> int | None:
    """An env-supplied int; the empty string selects the documented default."""
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def batch_max_items() -> int:
    """Scenes per ``/v1/audio/speech/batch`` call, at least one.

    The serve command is given the same value via ``--tts-batch-max-items`` so
    the server always accepts a full engine chunk; a chunk that large keeps the
    engine's concurrent-request cap saturated without one call's base64 audio
    growing without bound.
    """
    return max(1, _optional_int("D3_TTS_BATCH_MAX_ITEMS", DEFAULT_BATCH_MAX_ITEMS))


def build_serve_command() -> list[str]:
    """Compose the ``sgl-omni serve`` invocation from environment settings.

    Unset D3_* tuning variables leave the SGLang-Omni defaults in place; the
    command only names the flags the deployment actually overrides.

    The dotted stage flags (--tts_engine.*, --vocoder.*,
    --preprocessing.*) are the CLI surface of the sglang-omni commit pinned by
    SGLANG_OMNI_COMMIT in the Containerfile. When bumping that commit, verify
    these flag names against the serve CLI of the new commit.
    """
    port = int(os.environ.get("D3_PORT", str(DEFAULT_SERVER_PORT)))
    command = [
        sys.executable, "-m", "sglang_omni.cli", "serve",
        "--model-path", MODEL,
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    batch_items = batch_max_items()
    command.extend(["--tts-batch-max-items", str(batch_items)])
    engine_fraction = os.environ.get("D3_ENGINE_GPU_MEMORY_FRACTION", "").strip()
    if engine_fraction:
        command.extend(["--tts_engine.gpu_memory_fraction", engine_fraction])
    vocoder_fraction = os.environ.get("D3_VOCODER_GPU_MEMORY_FRACTION", "").strip()
    if vocoder_fraction:
        command.extend(["--vocoder.gpu_memory_fraction", vocoder_fraction])
    reserve = os.environ.get("D3_PREPROCESSING_RESERVE_BYTES", "").strip()
    if reserve:
        command.extend(["--preprocessing.total_reserve_bytes", reserve])
    running_requests = os.environ.get("D3_MAX_RUNNING_REQUESTS", "").strip()
    if running_requests:
        command.extend(["--tts_engine.factory.max_running_requests", running_requests])
    return command


def codec_hub_reference() -> tuple[str, str]:
    """The (repo_id, commit) of the vocoder codec pinned by this install."""
    from sglang_omni.models.fishaudio_drama3.config import DEFAULT_CODEC_PATH

    repo_id, separator, commit = DEFAULT_CODEC_PATH.partition("@")
    if not separator or len(commit) != 40:
        raise ValueError(f"Unexpected codec path {DEFAULT_CODEC_PATH!r}")
    return repo_id, commit


def download_models() -> None:
    """Populate the persistent Hugging Face cache without starting the server."""
    from huggingface_hub import hf_hub_download, snapshot_download

    snapshot_download(MODEL)
    repo_id, commit = codec_hub_reference()
    hf_hub_download(repo_id, "codec.pth", revision=commit)


# A leading "(instruction)" performance control, as written in the voxcpm2
# scripts (see voxcpm2's split_leading_instruction). Drama 3 takes the same
# content as a bracketed tag — an event/delivery marker, not literal text — so
# the control is translated in place and the shared scripts work for both.
_LEADING_INSTRUCTION_RE = re.compile(
    r"^\s*\((?P<instruction>[^()]*)\)\s*(?P<text>.*)$", re.DOTALL
)


def render_line_text(spoken_text: str) -> str:
    """Translate a leading (instruction) control into a Drama 3 [tag].

    A line with no leading control is returned unchanged. An empty control
    ("( ) Hello") is treated as no control and left as-is.
    """
    match = _LEADING_INSTRUCTION_RE.match(spoken_text)
    if match is None or not match.group("instruction").strip():
        return spoken_text
    rendered = f"[{match.group('instruction').strip()}]"
    text = match.group("text").strip()
    return f"{rendered} {text}" if text else rendered


def prepare_scene(request: Mapping[str, Any]) -> dict[str, Any] | None:
    """One scene as a multi-speaker batch item, or None if nothing is spoken.

    Speaker ids are assigned per scene in first-use order by voice path and
    gain (SpeakerSlots), so repeated voices share one ``<|speaker:N|>`` id and
    one reference. Each reference transcript carries its speaker tag, which
    is how the server binds a voice to an id. A line's leading
    ``(instruction)`` control is translated into a bracketed tag.
    """
    speakers = SpeakerSlots()
    segments: list[str] = []
    for content in request["dialogue_contents"]:
        if content.get("type") != "line":
            continue
        spoken_text = str(content.get("spoken_text", ""))
        if not line_is_synthesizable(
            str(content.get("handling", "normal")), spoken_text
        ):
            continue
        slot = speakers.assign(content["speaker"])
        segments.append(f"<|speaker:{slot}|> {render_line_text(spoken_text)}")
    if not segments:
        return None
    references = [
        {
            "audio_path": str(speaker["voice_path"]),
            "text": f"<|speaker:{slot}|> {speaker.get('transcript') or ''}",
        }
        for slot, speaker in enumerate(speakers.references)
    ]
    return {"input": " ".join(segments), "references": references}


def server_stdio() -> tuple[Any, int | None]:
    """The ``(stdout, stderr)`` arguments for the sibling server's Popen.

    ``stdout`` goes to ``DEVNULL`` so the server's stdout can never reach the
    protocol channel (the engine's fd 1); ``stderr`` is inherited, so the
    server's logging lands on the container's stderr and is visible in
    ``podman logs`` exactly as the in-process engines' model output is.
    """
    return subprocess.DEVNULL, None


class Drama3Engine:
    """Own the sibling sglang-omni server and batch scenes through its API."""

    def __init__(self) -> None:
        self._port = int(os.environ.get("D3_PORT", str(DEFAULT_SERVER_PORT)))
        self._process: subprocess.Popen | None = None
        self._ready = threading.Event()
        self._ready_error: BaseException | None = None

    # -- server lifecycle ---------------------------------------------------

    def start_server(self) -> None:
        """Spawn ``sgl-omni serve`` and begin its readiness check."""
        if self._process is not None:
            return
        command = build_serve_command()
        stdout, stderr = server_stdio()
        self._process = subprocess.Popen(command, stdout=stdout, stderr=stderr)
        threading.Thread(
            target=self._wait_for_health, name="drama3-server-readiness",
            daemon=True,
        ).start()

    def _wait_for_health(self) -> None:
        timeout = int(
            os.environ.get(
                "D3_STARTUP_TIMEOUT_SECONDS", str(DEFAULT_STARTUP_TIMEOUT_SECONDS)
            )
        )
        url = f"http://127.0.0.1:{self._port}{HEALTH_ENDPOINT}"
        deadline = time.monotonic() + timeout
        try:
            while True:
                process = self._process
                assert process is not None
                if process.poll() is not None:
                    raise RuntimeError(
                        f"sglang-omni server exited during startup "
                        f"(status {process.returncode})"
                    )
                try:
                    with urllib.request.urlopen(url, timeout=5) as response:
                        if response.status == 200:
                            document = json.loads(response.read())
                            if document.get("status") == "healthy":
                                break
                except (urllib.error.URLError, OSError, ValueError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"sglang-omni server was not healthy after {timeout}s"
                    )
                time.sleep(2)
            self._ready.set()
        except BaseException as exc:
            self._ready_error = exc
            self._ready.set()

    def wait_ready(self) -> None:
        """Block until the server reports healthy, or surface its failure."""
        self._ready.wait()
        if self._ready_error is not None:
            raise RuntimeError(
                f"{self._ready_error}\nThe server's log is on the container's "
                f"stderr (podman logs <container>)."
            ) from self._ready_error

    def shutdown_server(self) -> None:
        """Stop the sibling server; the container exit is the backstop."""
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()

    # -- batch protocol -----------------------------------------------------

    def _batch_payload(self, scenes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """The shared-defaults payload for one /v1/audio/speech/batch call."""
        payload: dict[str, Any] = {
            "items": [dict(scene) for scene in scenes],
            "response_format": "wav",
        }
        payload["temperature"] = _optional_float(
            "D3_TEMPERATURE", DEFAULT_TEMPERATURE
        )
        payload["top_p"] = _optional_float("D3_TOP_P", DEFAULT_TOP_P)
        top_k = _optional_int("D3_TOP_K", DEFAULT_TOP_K)
        if top_k:
            payload["top_k"] = top_k
        max_new_tokens = _optional_int("D3_MAX_NEW_TOKENS", 0)
        if max_new_tokens:
            payload["max_new_tokens"] = max_new_tokens
        return payload

    def _post_batch(self, scenes: Sequence[Mapping[str, Any]]) -> list[bytes]:
        """Send one batch and return the item WAV bytes in item order."""
        url = f"http://127.0.0.1:{self._port}{BATCH_ENDPOINT}"
        body = json.dumps(self._batch_payload(scenes)).encode("utf-8")
        request = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"},
            method="POST",
        )
        timeout = int(
            os.environ.get(
                "D3_REQUEST_TIMEOUT_SECONDS",
                str(DEFAULT_REQUEST_TIMEOUT_SECONDS),
            )
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                document = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise RuntimeError(
                f"Drama 3 batch request failed with HTTP {exc.code}: {detail}"
            ) from None
        results = document.get("results")
        if not isinstance(results, list):
            raise RuntimeError("Drama 3 batch response has no results list")
        by_index: dict[int, Mapping[str, Any]] = {}
        for result in results:
            if not isinstance(result, Mapping) or not isinstance(
                result.get("index"), int
            ):
                raise RuntimeError(f"Drama 3 batch result is malformed: {result!r}")
            by_index[result["index"]] = result
        if len(by_index) != len(scenes) or not all(
            index in by_index for index in range(len(scenes))
        ):
            raise RuntimeError(
                f"Drama 3 batch response covered {len(by_index)} of "
                f"{len(scenes)} items"
            )
        wavs: list[bytes] = []
        for index in range(len(scenes)):
            result = by_index[index]
            if result.get("error") or result.get("status") != "success":
                raise RuntimeError(
                    f"Drama 3 item {index} failed: {result.get('error')!r} "
                    f"(status {result.get('status')!r})"
                )
            audio_data = result.get("audio_data")
            if not audio_data:
                raise RuntimeError(f"Drama 3 item {index} returned no audio")
            wavs.append(base64.b64decode(audio_data))
        return wavs

    async def render_batch(self, requests):
        """Render a serialized batch without blocking the protocol event loop."""
        return await run_in_thread(self._render_batch, requests)

    def _render_batch(self, requests: Sequence[Mapping[str, Any]]):
        scenes = [prepare_scene(request) for request in requests]
        outputs = [Path(artifact_name(request)) for request in requests]
        active = [
            (index, scene) for index, scene in enumerate(scenes)
            if scene is not None
        ]
        if active:
            self.wait_ready()
            chunk_size = batch_max_items()
            for start in range(0, len(active), chunk_size):
                chunk = active[start : start + chunk_size]
                wavs = self._post_batch([scene for _, scene in chunk])
                for (index, _), wav in zip(chunk, wavs, strict=True):
                    outputs[index].write_bytes(wav)
        for index, scene in enumerate(scenes):
            if scene is None:
                write_pcm16_wav(
                    outputs[index], (), sample_rate=DEFAULT_SAMPLE_RATE
                )
        # No native line spans: one blob per scene, as with moss-ttsd. Line
        # timing is derived by the host's forced alignment.
        return [{"wav": output.name} for output in outputs]


def main() -> None:
    engine = Drama3Engine()
    engine.start_server()
    try:
        run_server(engine.render_batch, capabilities={"needs_transcript"})
    finally:
        engine.shutdown_server()


if __name__ == "__main__":
    main()
