"""Offline ComfyUI-Drama3 scene adapter; ComfyUI owns model execution."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

from radio_drama_tts_container import run_in_thread, run_server
from radio_drama_tts_container.server import artifact_name, write_pcm16_wav
from radio_drama_tts_container.lines import fill_ignored_line_spans, line_is_synthesizable

MODEL = "drama3_fp8experts_bf16.safetensors"
CODEC = "drama3_codec.safetensors"
REVISION = "28eee7f3ef71d7104de710ef956ecbaf793819f6"
MODES = {"line": "one take per line", "both": "one take per line, hearing the line before",
         "single": "one take per speaker", "together": "together"}


def render_line_text(text):
    controls = []
    while (match := re.match(r"^\s*\(([^()]*)\)\s*(.*)$", text, re.S)) and match[1].strip():
        controls.append(f"[{match[1].strip()}]")
        text = match[2]
    if controls:
        text = " ".join([*controls, text])
    # Scope tags are intentionally not a closed vocabulary. Preserve bracket directions.
    stack = []
    def replace(match):
        sign, tag = match.groups()
        if sign == "+":
            stack.append(tag)
            return f"<{tag}>"
        if not stack or stack.pop() != tag:
            raise ValueError(f"Unmatched Drama3 scope closing tag: {tag}")
        return f"</{tag}>"
    text = re.sub(r"\[([+-])([^\[\]\s<>]+)\]", replace, text)
    if stack:
        raise ValueError(f"Unclosed Drama3 scope: {stack[-1]}")
    return text


def request_mode(parameters):
    unknown = set(parameters) - MODES.keys()
    if unknown:
        raise ValueError(f"Unknown Drama3 parameters: {sorted(unknown)}")
    if len(parameters) > 1:
        raise ValueError("Choose at most one Drama3 mode: line, both, single, together")
    # Presence selects the mode, including a false boolean value.
    return MODES[next(iter(parameters), "both")]


def download_models():
    from huggingface_hub import hf_hub_download
    for name, folder in [(MODEL, "diffusion_models"), (CODEC, "vae")]:
        source = hf_hub_download("PedroMarinhoDev/Drama-3-ComfyUI", name, revision=REVISION)
        target = Path("/models/huggingface/drama3") / folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() and target.resolve() == Path(source).resolve():
            continue
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Refusing to replace checkpoint path {target}")
        target.symlink_to(source)


class Drama3Engine:
    def __init__(self):
        self.port = int(os.environ.get("D3_PORT", "8188"))
        self.process = None

    def api(self, path, data=None):
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}",
            data=None if data is None else json.dumps(data).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(exc.read().decode()) from exc

    def start_server(self):
        self.process = subprocess.Popen([sys.executable, "/opt/ComfyUI/main.py", "--listen", "127.0.0.1",
            "--port", str(self.port), "--disable-auto-launch", "--disable-metadata",
            "--extra-model-paths-config", "/opt/drama3_paths.yaml"],
            stdout=sys.stderr, stderr=sys.stderr)
        deadline = time.monotonic() + int(os.environ.get("D3_STARTUP_TIMEOUT_SECONDS", "300"))
        while True:
            if self.process.poll() is not None:
                raise RuntimeError(f"ComfyUI exited: {self.process.returncode}")
            try:
                info = self.api("/object_info")
                if "Drama3Generate" not in info or "RadioDrama3Export" not in info:
                    raise RuntimeError("ComfyUI did not load the Drama3 nodes; inspect stderr")
                return
            except (urllib.error.URLError, TimeoutError):
                if time.monotonic() >= deadline:
                    raise TimeoutError("ComfyUI startup timeout")
                time.sleep(1)

    def shutdown_server(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def render(self, request):
        mode = request_mode(request.get("parameters", {}))
        authored = [line for line in request["dialogue_contents"] if line.get("type") == "line"]
        kept = [line for line in authored if line_is_synthesizable(line.get("handling", "normal"), line.get("spoken_text", ""))]
        output = Path(artifact_name(request)).absolute()
        if not kept:
            write_pcm16_wav(output, [], sample_rate=44100)
            return {"wav": output.name, "dialogue_line_spans": [[0, 0] for _ in authored]}
        graph = {}
        def node(kind, **inputs):
            key = str(len(graph) + 1)
            graph[key] = {"class_type": kind, "inputs": inputs}
            return [key, 0]
        model = node("Drama3Loader", model_name=MODEL, experts=os.environ.get("D3_EXPERTS", "in VRAM"),
                     expert_cache_gb=float(os.environ.get("D3_EXPERT_CACHE_GB", "0")),
                     second_gpu="none", split_layer=0, pin_experts=True)
        model = node("Drama3SpeedOptions", model=model,
            lines_at_once=1,
            repeatable_takes=os.environ.get("D3_REPEATABLE_TAKES", "0") == "1")
        codec = node("Drama3CodecLoader", codec_name=CODEC)
        cast, voices, texts = {}, {}, []
        for line in kept:
            speaker = line["speaker"]
            identity = (speaker["voice_path"], speaker.get("transcript") or "")
            if identity not in cast:
                slot = len(cast)
                if slot >= 16:
                    raise ValueError("Drama3 supports at most 16 voices")
                if not identity[1].strip():
                    raise ValueError("Drama3 requires an exact voice reference transcript")
                cast[identity] = slot
                # No reference cutting: transcript must continue to describe the whole clip.
                audio = node("RadioDrama3Reference", path=str(Path(identity[0]).absolute()))
                voices[f"voices.voice{slot}"] = node("Drama3EncodeVoice", codec=codec, audio=audio, transcript=identity[1])
            texts.append((cast[identity], render_line_text(line["spoken_text"])))
        codes = node("Drama3Generate", model=model,
            text="\n".join(f"<|speaker:{slot}|> {text}" for slot, text in texts),
            **voices, seed=int(os.environ.get("D3_SEED", "0")),
            temperature=float(os.environ.get("D3_TEMPERATURE", "1")),
            top_p=float(os.environ.get("D3_TOP_P", "0.9")), top_k=int(os.environ.get("D3_TOP_K", "0")),
            max_frames=int(os.environ.get("D3_MAX_FRAMES", "0")), split_long_text=True,
            speakers=mode, voice_guidance=float(os.environ.get("D3_VOICE_GUIDANCE", "0")))
        metadata = output.with_suffix(".json")
        node("RadioDrama3Export", codec=codec, codes=codes, path=str(output), expected=json.dumps(texts), mode=mode)
        prompt_id = self.api("/prompt", {"prompt": graph, "client_id": str(uuid.uuid4())})["prompt_id"]
        deadline = time.monotonic() + int(os.environ.get("D3_REQUEST_TIMEOUT_SECONDS", "7200"))
        while True:
            if self.process.poll() is not None:
                raise RuntimeError("ComfyUI exited during generation")
            history = self.api(f"/history/{prompt_id}").get(prompt_id)
            if history:
                if history["status"]["status_str"] != "success":
                    raise RuntimeError(f"ComfyUI generation failed: {history['status']}")
                break
            if time.monotonic() >= deadline:
                self.api("/interrupt", {})
                raise TimeoutError("Drama3 generation timed out")
            time.sleep(1)
        spans = json.loads(metadata.read_text()).get("spans")
        metadata.unlink()
        if spans is None:
            return {"wav": output.name}
        ignored = [not line_is_synthesizable(line.get("handling", "normal"), line.get("spoken_text", "")) for line in authored]
        return {"wav": output.name, "dialogue_line_spans": fill_ignored_line_spans(spans, ignored)}

    async def render_batch(self, requests):
        return await run_in_thread(lambda: [self.render(request) for request in requests])


def main():
    engine = Drama3Engine()
    try:
        engine.start_server()
        run_server(engine.render_batch, capabilities={"needs_transcript", "engine_parameters"})
    finally:
        engine.shutdown_server()


if __name__ == "__main__":
    main()
