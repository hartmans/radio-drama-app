import asyncio
import base64
import io
import json
import socket
import sys

import httpx
import numpy as np
import pytest
import soundfile as sf
from carthage.dependency_injection import AsyncInjector, InjectionKey

from radio_drama.cache import CACHE_DIRECTORY_KEY
from radio_drama.config import ProductionConfig
from radio_drama.dialogue import DialogueLine, ScriptRenderRequest, SpeakerVoiceReference, TtsResource
from radio_drama.init import radio_drama_injector
from radio_drama.openai_tts import OpenAITtsResource
from radio_drama.proxy import ProxyTtsResource
from radio_drama.tts_config import configured_tts_resource, load_tts_configs


def test_mixed_config(tmp_path):
    path = tmp_path / "tts.toml"
    path.write_text('[tts.Box]\nimage="container"\ncommand=["run"]\n'
                    '[tts.Web]\nbase_url="http://localhost:8080/v1"\n')
    configs = load_tts_configs(path)
    assert issubclass(configured_tts_resource(configs["box"]), ProxyTtsResource)
    assert issubclass(configured_tts_resource(configs["web"]), OpenAITtsResource)
    for invalid in ('command=["server"]', 'image="x"\nbase_url="https://example.org"',
                    'base_url="bad"', 'api_key="x"'):
        path.write_text("[tts.bad]\n" + invalid)
        with pytest.raises(ValueError):
            load_tts_configs(path)


def _injector(tmp_path, monkeypatch, config):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    directory = tmp_path / "radio-drama"
    directory.mkdir()
    (directory / "tts.toml").write_text("[tts.qwen]\n" + config)
    injector = radio_drama_injector(
        config=ProductionConfig(output_sample_rate=8000, output_channels=1),
        event_loop=asyncio.get_running_loop(),
    )
    injector.add_provider(CACHE_DIRECTORY_KEY, tmp_path / "cache")
    return injector


def test_clone_cues_and_timing(tmp_path, monkeypatch):
    bodies = []
    takes = []

    async def post(client, url, *, json):
        assert str(client.base_url.join(url)) == "http://localhost:8080/v1/audio/speech"
        assert client.headers["Authorization"] == "Bearer notneeded"
        bodies.append(json)
        buffer = io.BytesIO()
        sf.write(buffer, np.full(800, len(bodies) / 20), 8000, format="WAV")
        takes.append(base64.b64encode(buffer.getvalue()).decode())
        return httpx.Response(200, request=httpx.Request("POST", url), content=buffer.getvalue())

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    path = tmp_path / "sample.wav"
    sf.write(path, .2 * np.sin(np.arange(16000) / 6), 8000)
    a = SpeakerVoiceReference("A", "same", path, transcript="Original")
    b = SpeakerVoiceReference("B", "same", path, transcript="Original")

    async def run():
        injector = _injector(tmp_path, monkeypatch, """
base_url = "http://localhost:8080/v1"
model = "demo"
needs_transcript = true
extra_body = { flow_steps = 20 }
""")
        try:
            resource = await injector(AsyncInjector).get_instance_async(InjectionKey(TtsResource, tts="qwen"))
            assert isinstance(resource, OpenAITtsResource)
            request = ScriptRenderRequest(dialogue_lines=[
                DialogueLine(a, "(sad) One—two"),
                DialogueLine(b, "Hello"),
                DialogueLine(a, "Three"),
                DialogueLine(a, "()Ignored", handling="ignore"),
                DialogueLine(a, "Four"),
                DialogueLine(a, "(quiet)"),
                DialogueLine(a, "Five"),
                DialogueLine(a, "Six"),
                DialogueLine(a, "() Seven"),
                DialogueLine(a, "(angry)Eight"),
                DialogueLine(a, "[]"),
                DialogueLine(a, "Nine"),
                DialogueLine(a, "(quiet)Ten"),
            ])
            registration = await resource.register_request(request)
            assert not bodies
            result = await registration.render()
            assert result.frame_count == 8000
            spans = result.timing.dialogue_lines
            assert len(spans) == 13
            assert spans[3].start == spans[3].end == .3
            assert spans[5].start == spans[5].end == .4
            assert spans[10].start == spans[10].end == .8
            assert spans[-1].end == 1.0
            await (await resource.register_request(request)).render()
            assert len(bodies) == 10
            await (await resource.register_request(
                ScriptRenderRequest(dialogue_lines=[DialogueLine(a, "New")])
            )).render()
        finally:
            injector.close()

    asyncio.run(run())
    assert [body["input"] for body in bodies] == [
        "(sad)One—two", "Hello", "Three", "Four", "(quiet)Five", "Six", "Seven", "(angry)Eight",
        "Nine", "(quiet)Ten", "New",
    ]
    original = bodies[0]["speaker_ref_b64"]
    assert [body["speaker_ref_b64"] for body in bodies] == [
        original, original, takes[0], takes[0], original, takes[4], original, original,
        original, original, original,
    ]
    assert bodies[2]["speaker_ref_text"] == "One—two"
    assert bodies[5]["speaker_ref_text"] == "Five"
    assert bodies[0]["model"] == "demo" and bodies[0]["flow_steps"] == 20


def test_managed_named_voice(tmp_path, monkeypatch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = tmp_path / "server.py"
    server.write_text("""
import os, wave, io, json
from http.server import BaseHTTPRequestHandler, HTTPServer

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        assert self.path == '/v1/audio/speech'
        assert self.headers['Authorization'] == 'Bearer test'
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert body == dict(model='qwen', voice='ash', input='Hello', response_format='wav',
                            instructions='happy')
        audio = io.BytesIO()
        with wave.open(audio, 'wb') as f:
            f.setparams((1, 2, 8000, 0, 'NONE', ''))
            f.writeframes(bytes(1600))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(audio.getvalue())

HTTPServer(('127.0.0.1', int(os.environ['PORT'])), Handler).serve_forever()
""")

    async def run():
        injector = _injector(tmp_path, monkeypatch, f"""
base_url = "http://127.0.0.1:{port}/v1/"
api_key = "test"
voice = "ash"
command = {json.dumps([sys.executable, str(server)])}
environment = {{ PORT = "{port}" }}
startup_timeout = 5
""")
        try:
            resource = await injector(AsyncInjector).get_instance_async(InjectionKey(TtsResource, tts="qwen"))
            a = SpeakerVoiceReference("A", "unused", tmp_path / "missing.wav")
            request = ScriptRenderRequest(dialogue_lines=[DialogueLine(a, "(happy)Hello")])
            registration = await resource.register_request(request)
            assert resource._process is None
            assert (await registration.render()).frame_count == 800
            process = resource._process
            assert process.poll() is None
        finally:
            injector.close()
        assert process.poll() is not None

    asyncio.run(run())


def test_failed_command_and_silent_script(tmp_path, monkeypatch):
    async def run():
        injector = _injector(tmp_path, monkeypatch, f"""
base_url = "http://127.0.0.1:1/v1"
command = {json.dumps([sys.executable, "-c", "raise SystemExit(7)"])}
voice = "ash"
startup_timeout = 5
""")
        try:
            resource = await injector(AsyncInjector).get_instance_async(InjectionKey(TtsResource, tts="qwen"))
            speaker = SpeakerVoiceReference("A", "unused", tmp_path / "missing.wav")
            silent = ScriptRenderRequest(dialogue_lines=[DialogueLine(speaker, "()")])
            result = await (await resource.register_backend_request(silent)).render()
            assert result.frame_count == 0
            assert result.timing.dialogue_lines[0].end == 0
            assert resource._process is None
            spoken = ScriptRenderRequest(dialogue_lines=[DialogueLine(speaker, "Hello")])
            with pytest.raises(RuntimeError, match="exited with status 7"):
                await (await resource.register_request(spoken)).render()
        finally:
            injector.close()

    asyncio.run(run())
