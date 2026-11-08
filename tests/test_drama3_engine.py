"""Unit tests for the Drama 3 SGLang-Omni proxy adapter.

Only nontrivial logic is tested here: scene construction (speaker tagging and
reference deduplication), readiness signalling (the success path must set the
event; a server that exits must surface its error), and batch response
handling (ordering, failures). Server flag names and sampling pass-through are
not — the live app run is the gate for those, and the serve-CLI flag names are
noted in the source instead.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import wave

import pytest

from radio_drama_tts_container import artifact_name
from tts_engines.drama3 import engine as drama3


def _wav_bytes(frames: int = 100, sample_rate: int = 44_100) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(b"\x00\x00" * frames)
    return buffer.getvalue()


def _request(label: str, lines: list[dict]) -> dict:
    return {"first_words": label, "dialogue_contents": lines}


def _line(speaker: dict, text: str, **extra) -> dict:
    return {"type": "line", "spoken_text": text, "speaker": speaker, **extra}


def _speaker(name: str, transcript: str = "A reference take.") -> dict:
    return {"voice_path": f"/voices/{name}.wav", "transcript": transcript}


class _FakeResponse:
    def __init__(self, document: dict):
        self.status = 200
        self._data = json.dumps(document).encode("utf-8")

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def _install_urlopen(monkeypatch, documents, captured):
    """Fake the batch endpoint; one canned document per call."""

    def fake_urlopen(request, timeout=None):
        captured.append(json.loads(request.data))
        return _FakeResponse(documents.pop(0))

    monkeypatch.setattr(drama3.urllib.request, "urlopen", fake_urlopen)


def _batch_document(wavs: list[bytes]) -> dict:
    return {
        "id": "speech-batch-test",
        "results": [
            {
                "index": index,
                "status": "success",
                "audio_data": base64.b64encode(wav).decode("ascii"),
            }
            for index, wav in enumerate(wavs)
        ],
    }


def test_prepare_scene_tags_lines_and_dedups_speakers():
    guide = _speaker("guide")
    builder = _speaker("builder", "Another reference take.")
    scene = drama3.prepare_scene(_request("scene", [
        _line(guide, "Line one."),
        _line(builder, "Line two."),
        _line(guide, "Line three."),
        _line(guide, "Line four", handling="ignore"),
        _line(guide, "   "),
        {"type": "gap", "label": "beat"},
    ]))

    assert scene == {
        "input": (
            "<|speaker:0|> Line one. <|speaker:1|> Line two. "
            "<|speaker:0|> Line three."
        ),
        "references": [
            {
                "audio_path": "/voices/guide.wav",
                "text": "<|speaker:0|> A reference take.",
            },
            {
                "audio_path": "/voices/builder.wav",
                "text": "<|speaker:1|> Another reference take.",
            },
        ],
    }


def test_prepare_scene_returns_none_when_nothing_is_spoken():
    guide = _speaker("guide")
    assert drama3.prepare_scene(_request("silent", [
        _line(guide, "guidance", handling="ignore"),
        _line(guide, ""),
        {"type": "gap", "label": "beat"},
    ])) is None
    assert drama3.prepare_scene(_request("empty", [])) is None


def test_render_line_text_translates_leading_instruction():
    assert drama3.render_line_text(
        "(laugh) Hello there."
    ) == "[laugh] Hello there."
    assert drama3.render_line_text("  (frightened)  Run!  ") == "[frightened] Run!"


def test_render_line_text_leaves_non_control_lines_unchanged():
    assert drama3.render_line_text("Hello there.") == "Hello there."
    # A parenthetical that is not leading is not a control.
    assert drama3.render_line_text("Hello (whisper) there.") == "Hello (whisper) there."
    # An empty control is not a control.
    assert drama3.render_line_text("( ) Hello.") == "( ) Hello."


def test_prepare_scene_translates_instruction_tags():
    scene = drama3.prepare_scene(_request("scene", [
        _line(_speaker("guide"), "(laugh) Line one."),
        _line(_speaker("builder"), "Line two."),
    ]))
    assert scene["input"] == (
        "<|speaker:0|> [laugh] Line one. <|speaker:1|> Line two."
    )


class _AliveProcess:
    def poll(self):
        return None


class _ExitedProcess:
    returncode = 0

    def poll(self):
        return 0


def test_readiness_signals_on_success(monkeypatch):
    """The healthy path must set the event; previously it only did so on error."""
    engine = drama3.Drama3Engine()
    engine._process = _AliveProcess()
    monkeypatch.setattr(
        drama3.urllib.request, "urlopen",
        lambda request, timeout=None: _FakeResponse({"status": "healthy"}),
    )

    engine._wait_for_health()

    assert engine._ready.is_set()
    assert engine._ready_error is None
    engine.wait_ready()  # must not raise


def test_readiness_surfaces_server_exit(monkeypatch):
    engine = drama3.Drama3Engine()
    engine._process = _ExitedProcess()

    engine._wait_for_health()

    assert engine._ready.is_set()
    assert isinstance(engine._ready_error, RuntimeError)
    with pytest.raises(RuntimeError, match="exited during startup"):
        engine.wait_ready()


def test_post_batch_returns_items_in_request_order(monkeypatch):
    captured = []
    wav_a, wav_b = _wav_bytes(10), _wav_bytes(20)
    document = _batch_document([wav_a, wav_b])
    document["results"] = list(reversed(document["results"]))
    _install_urlopen(monkeypatch, [document], captured)

    wavs = drama3.Drama3Engine()._post_batch(
        [{"input": "a"}, {"input": "b"}]
    )

    assert wavs == [wav_a, wav_b]


def test_post_batch_reports_a_failed_item(monkeypatch):
    captured = []
    document = _batch_document([_wav_bytes(5), _wav_bytes(5)])
    document["results"][0].update(status="error", error={"message": "boom"})
    _install_urlopen(monkeypatch, [document], captured)

    with pytest.raises(RuntimeError, match="item 0 failed"):
        drama3.Drama3Engine()._post_batch([{"input": "a"}, {"input": "b"}])


def test_post_batch_rejects_incomplete_responses(monkeypatch):
    captured = []
    _install_urlopen(monkeypatch, [_batch_document([_wav_bytes(5)])], captured)

    with pytest.raises(RuntimeError, match="1 of 2"):
        drama3.Drama3Engine()._post_batch([{"input": "a"}, {"input": "b"}])


def test_render_batch_writes_one_wav_per_scene(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    captured = []
    wavs = [_wav_bytes(100), _wav_bytes(200)]
    documents = [_batch_document(wavs)]
    _install_urlopen(monkeypatch, documents, captured)

    engine = drama3.Drama3Engine()
    engine._ready.set()
    guide = _speaker("guide")
    requests = [
        _request("spoken", [_line(guide, "one"), _line(_speaker("x"), "two")]),
        _request("silent", [_line(guide, "guidance", handling="ignore")]),
        _request("loud", [_line(guide, "three")]),
    ]
    results = asyncio.run(engine.render_batch(requests))

    # Scenes are batch items in one call; the empty scene is not sent.
    assert [item["input"] for item in captured[0]["items"]] == [
        "<|speaker:0|> one <|speaker:1|> two",
        "<|speaker:0|> three",
    ]
    assert len(captured) == 1
    assert [result["wav"] for result in results] == [
        artifact_name(request) for request in requests
    ]
    assert all("dialogue_line_spans" not in result for result in results)
    with wave.open(results[1]["wav"], "rb") as source:
        assert source.getnframes() == 0
    assert not list(tmp_path.glob("*.line-*.wav"))
