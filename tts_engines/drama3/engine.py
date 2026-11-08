"""Radio-drama proxy adapter for Fish Audio Drama 3 served by SGLang-Omni.

The Drama 3 model runs in a sibling ``sgl-omni serve`` process that this
container starts at boot; this module renders every dialogue line as a
single-speaker item on the server's ``/v1/audio/speech/batch`` endpoint (one
reference per line) and concatenates the per-line segments back into one
scene WAV.

Line-by-line rendering is deliberate, not incidental: when several distinct
reference voices share a single multi-speaker request, the model blends them
unreliably — close references collapse into one another until the
attribution is unrecognizable. Synthesizing each line in isolation, with
only its own speaker's reference, keeps every voice correctly bound. The
server's continuous batching still runs the lines concurrently (capped by
``D3_MAX_RUNNING_REQUESTS``) and reuses its reference-encode cache for
repeated voices, so the isolation does not serialize generation.

Because the adapter concatenates the per-line segments itself, it knows each
line's boundaries and reports native ``dialogue_line_spans`` directly — no
host forced alignment is required.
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
from typing import Any

from radio_drama_tts_container import (
    finish_line_work,
    prepare_line_work,
    remove_line_work,
    run_in_thread,
    run_server,
)


MODEL = os.environ.get("D3_MODEL", "fishaudio/drama-3")
BATCH_ENDPOINT = "/v1/audio/speech/batch"
HEALTH_ENDPOINT = "/health"
DEFAULT_SERVER_PORT = 8000
DEFAULT_BATCH_MAX_ITEMS = 1024
DEFAULT_STARTUP_TIMEOUT_SECONDS = 1800
DEFAULT_REQUEST_TIMEOUT_SECONDS = 3600
# The codec's native rate; the per-line segments and the assembled scene
# WAVs share it. Each segment reports its own rate in the WAV header.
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
    """Lines per ``/v1/audio/speech/batch`` call, at least one.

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


def line_item(line: Mapping[str, Any]) -> dict[str, Any]:
    """One synthesizable line as a single-speaker batch item.

    The reference carries the line's own voice and its transcript; the server
    binds it to speaker 0 automatically, so no speaker tag is written. A
    leading ``(instruction)`` control in the line is translated into a Drama 3
    bracketed tag.
    """
    speaker = line["speaker"]
    return {
        "input": render_line_text(str(line["spoken_text"])),
        "references": [
            {
                "audio_path": str(speaker["voice_path"]),
                "text": str(speaker.get("transcript") or ""),
            }
        ],
    }


def server_stdio() -> tuple[Any, int | None]:
    """The ``(stdout, stderr)`` arguments for the sibling server's Popen.

    ``stdout`` goes to ``DEVNULL`` so the server's stdout can never reach the
    protocol channel (the engine's fd 1); ``stderr`` is inherited, so the
    server's logging lands on the container's stderr and is visible in
    ``podman logs`` exactly as the in-process engines' model output is.
    """
    return subprocess.DEVNULL, None


class Drama3Engine:
    """Own the sibling sglang-omni server and render lines through its API."""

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

    def _batch_payload(self, items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """The shared-defaults payload for one /v1/audio/speech/batch call."""
        payload: dict[str, Any] = {
            "items": [dict(item) for item in items],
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

    def _post_batch(self, items: Sequence[Mapping[str, Any]]) -> list[bytes]:
        """Send one batch and return the item WAV bytes in item order."""
        url = f"http://127.0.0.1:{self._port}{BATCH_ENDPOINT}"
        body = json.dumps(self._batch_payload(items)).encode("utf-8")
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
        if len(by_index) != len(items) or not all(
            index in by_index for index in range(len(items))
        ):
            raise RuntimeError(
                f"Drama 3 batch response covered {len(by_index)} of "
                f"{len(items)} items"
            )
        wavs: list[bytes] = []
        for index in range(len(items)):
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
        outputs, work = prepare_line_work(requests)
        try:
            if work:
                self.wait_ready()
                items = [line_item(item.line) for item in work]
                chunk_size = batch_max_items()
                for start in range(0, len(items), chunk_size):
                    chunk = items[start : start + chunk_size]
                    wavs = self._post_batch(chunk)
                    for item, wav in zip(
                        work[start : start + chunk_size], wavs, strict=True
                    ):
                        item.path.write_bytes(wav)
            return finish_line_work(
                outputs, work, requests, sample_rate=DEFAULT_SAMPLE_RATE
            )
        finally:
            remove_line_work(work)


def main() -> None:
    engine = Drama3Engine()
    engine.start_server()
    try:
        run_server(engine.render_batch, capabilities={"needs_transcript"})
    finally:
        engine.shutdown_server()


if __name__ == "__main__":
    main()
