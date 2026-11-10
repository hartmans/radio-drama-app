from __future__ import annotations

import asyncio

import sys
import types
import wave
from pathlib import Path

import numpy as np

from radio_drama.proxy import load_proxy_tts_configs
from radio_drama_tts_container import (
    SpeakerSlots,
    artifact_name,
    fill_ignored_line_spans,
    finish_line_work,
    line_is_synthesizable,
    prepare_line_work,
)
from tts_engines.chatterbox.engine import ChatterboxEngine
from tts_engines.zonos.engine import (
    ZonosEngine,
    _EosTracker,
    _finish_prerolled_audio,
    _generate_nonempty_codes,
)
from tts_engines.voxcpm2.engine import VoxCPM2Engine
from tts_engines.voxcpm2_longform.engine import VoxCPM2Engine as VoxCPM2LongformEngine
from tts_engines.moss_ttsd.engine import MossTtsdEngine, PreparedRequest


def _request(label: str, words: tuple[str, ...]) -> dict:
    speaker = {"voice_path": "/voices/narrator.wav"}
    return {
        "first_words": label,
        "dialogue_contents": [
            {"type": "line", "spoken_text": word, "speaker": speaker} for word in words
        ],
    }


def _save_wav(path: str, samples, sample_rate: int) -> None:
    values = np.asarray(samples).reshape(-1)
    with wave.open(path, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes((values * 32767).astype("<i2").tobytes())


def test_shared_line_assembly_preserves_script_boundaries_and_timing(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    requests = [_request("first", ("one", "two")), _request("second", ("three",))]
    outputs, work = prepare_line_work(requests)
    for index, item in enumerate(work, 1):
        _save_wav(str(item.path), np.zeros(index * 10), 100)

    results = finish_line_work(outputs, work, requests, sample_rate=100)

    assert results[0]["dialogue_line_spans"] == [[0.0, 0.1], [0.1, 0.3]]
    assert results[1]["dialogue_line_spans"] == [[0.0, 0.3]]
    with wave.open(results[0]["wav"], "rb") as source:
        assert source.getnframes() == 30


def test_line_is_synthesizable_skips_ignored_and_empty_lines():
    assert line_is_synthesizable("normal", "hello")
    assert not line_is_synthesizable("ignore", "guidance")
    assert not line_is_synthesizable("normal", "   ")
    assert not line_is_synthesizable("special", "")


def test_fill_ignored_line_spans_zero_fills_skipped_lines():
    assert fill_ignored_line_spans([(0.0, 0.5), (0.5, 1.0), (1.0, 1.5)],
                                   [False, True, False, True, False]) == [
        (0.0, 0.5), (0.5, 0.5), (0.5, 1.0), (1.0, 1.0), (1.0, 1.5),
    ]
    # Leading skips fall to 0.0; trailing skips fall to the final end.
    assert fill_ignored_line_spans([(0.0, 1.0)], [True, False, True]) == [
        (0.0, 0.0), (0.0, 1.0), (1.0, 1.0),
    ]
    # Nothing synthesized leaves every authored line zero-width at 0.0.
    assert fill_ignored_line_spans([], [True, True]) == [(0.0, 0.0), (0.0, 0.0)]


def test_line_assembly_skips_ignored_lines_and_zero_fills_timing(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    speaker = {"voice_path": "/voices/narrator.wav"}
    request = {
        "first_words": "hello",
        "dialogue_contents": [
            {"type": "line", "spoken_text": "one", "speaker": speaker, "handling": "normal"},
            {"type": "line", "spoken_text": "guidance", "speaker": speaker, "handling": "ignore"},
            {"type": "line", "spoken_text": "two", "speaker": speaker, "handling": "normal"},
        ],
    }
    outputs, work = prepare_line_work([request])

    # Only the synthesizable lines are scheduled for the model.
    assert [item.line["spoken_text"] for item in work] == ["one", "two"]
    for index, item in enumerate(work, 1):
        _save_wav(str(item.path), np.zeros(index * 10), 100)

    results = finish_line_work(outputs, work, [request], sample_rate=100)

    # One span per authored line; the skipped line is zero-width at its boundary.
    assert results[0]["dialogue_line_spans"] == [[0.0, 0.1], [0.1, 0.1], [0.1, 0.3]]
    with wave.open(results[0]["wav"], "rb") as source:
        assert source.getnframes() == 30


def test_zonos_batches_lines_across_pending_scripts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ZONOS_BATCH_SIZE", "2")
    monkeypatch.setitem(
        sys.modules, "torchaudio", types.SimpleNamespace(save=_save_wav)
    )
    seen = []

    class FakeEngine(ZonosEngine):
        def load_model(self):
            return types.SimpleNamespace(
                autoencoder=types.SimpleNamespace(sampling_rate=100)
            )

        def synthesize_batch(self, lines):
            seen.append([line["spoken_text"] for line in lines])
            return [np.zeros((1, 10)) for _ in lines]

    results = asyncio.run(FakeEngine().render_batch(
        [_request("first", ("one", "two")), _request("second", ("three",))]
    ))

    assert seen == [["one", "two"], ["three"]]
    assert [len(result["dialogue_line_spans"]) for result in results] == [
        2,
        1,
    ]
    assert not list(tmp_path.glob("*.line-*.wav"))


def test_zonos_render_batch_skips_ignored_lines(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ZONOS_BATCH_SIZE", "2")
    monkeypatch.setitem(
        sys.modules, "torchaudio", types.SimpleNamespace(save=_save_wav)
    )
    seen = []

    class FakeEngine(ZonosEngine):
        def load_model(self):
            return types.SimpleNamespace(
                autoencoder=types.SimpleNamespace(sampling_rate=100)
            )

        def synthesize_batch(self, lines):
            seen.append([line["spoken_text"] for line in lines])
            return [np.zeros((1, 10)) for _ in lines]

    speaker = {"voice_path": "/voices/narrator.wav"}
    request = {
        "first_words": "hello",
        "dialogue_contents": [
            {"type": "line", "spoken_text": "one", "speaker": speaker, "handling": "normal"},
            {"type": "line", "spoken_text": "guidance", "speaker": speaker, "handling": "ignore"},
            {"type": "line", "spoken_text": "two", "speaker": speaker, "handling": "normal"},
        ],
    }
    results = asyncio.run(FakeEngine().render_batch([request]))

    # The ignored line never reaches the model.
    assert seen == [["one", "two"]]
    # One span per authored line, zero-width where the line was skipped.
    assert results[0]["dialogue_line_spans"] == [[0.0, 0.1], [0.1, 0.1], [0.1, 0.2]]
    assert not list(tmp_path.glob("*.line-*.wav"))


def test_zonos_tracks_each_batched_items_eos_before_padding():
    import torch

    tracker = _EosTracker(batch_size=2, eos_token_id=1024)

    assert tracker(torch.empty((2, 9, 0), dtype=torch.long), 0, 20)
    assert tracker(torch.tensor([[[7]], [[8]]]), 1, 20)
    assert tracker(torch.tensor([[[1024]], [[9]]]), 4, 20)
    assert tracker(torch.tensor([[[1024]], [[1024]]]), 9, 20)
    assert tracker.lengths(default=20) == [4, 9]


def test_zonos_retries_initial_eos_before_decoding():
    import torch

    class FakeModel:
        eos_token_id = 1024

        def __init__(self):
            self.calls = 0

        def generate(self, _conditioning, **_kwargs):
            self.calls += 1
            length = 0 if self.calls == 1 else 5
            return torch.zeros((2, 9, length), dtype=torch.long)

    model = FakeModel()
    codes, tracker = _generate_nonempty_codes(model, object(), batch_size=2, attempts=3)

    assert model.calls == 2
    assert codes.shape == (2, 9, 5)
    assert tracker.lengths(default=codes.shape[-1]) == [5, 5]


def test_zonos_removes_silence_context_and_fades_onset():
    import torch

    audio = torch.ones((1, 1200))
    result = _finish_prerolled_audio(audio, prefix_samples=200, sample_rate=1000)

    assert result.shape == (1, 1000)
    assert result[0, 0] == 0
    assert 0 < result[0, 1] < 1
    assert result[0, 4] == 1


def test_chatterbox_reuses_each_speaker_conditioning():
    calls = []
    conditions = []

    class FakeModel:
        conds = None

        def prepare_conditionals(self, path):
            calls.append(path)
            self.conds = object()

    engine = ChatterboxEngine()
    engine.model = FakeModel()

    first = engine.speaker_conditionals("/voices/one.wav")
    second = engine.speaker_conditionals("/voices/one.wav")

    assert first is second
    assert calls == ["/voices/one.wav"]


def test_voxcpm2_holds_the_controlled_line_as_the_continuation_prompt(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VOXCPM_INFERENCE_TIMESTEPS", raising=False)
    calls = []

    class FakeModel:
        tts_model = types.SimpleNamespace(sample_rate=48_000)

        def generate(self, **kwargs):
            calls.append(kwargs)
            return np.zeros(48_000, dtype=np.float32)

    engine = VoxCPM2Engine()
    engine.model = FakeModel()
    requests = [
        _request("first", ("one", "(flustered) two", "three", "four"))
    ]
    requests[0]["dialogue_contents"][0]["speaker"]["transcript"] = "Reference."

    results = asyncio.run(engine.render_batch(requests))

    assert [call["text"] for call in calls] == [
        "one",
        "(flustered) two",
        "three",
        "four",
    ]
    assert all(call["inference_timesteps"] == 20 for call in calls)
    assert calls[0]["reference_wav_path"] == "/voices/narrator.wav"
    assert calls[0]["prompt_wav_path"] == "/voices/narrator.wav"
    assert calls[0]["prompt_text"] == "Reference."
    assert calls[1]["reference_wav_path"] == "/voices/narrator.wav"
    assert "prompt_wav_path" not in calls[1]
    assert calls[2]["reference_wav_path"] == "/voices/narrator.wav"
    assert calls[2]["prompt_wav_path"].endswith(".line-1.wav")
    assert calls[2]["prompt_text"] == "two"
    assert calls[3]["reference_wav_path"] == "/voices/narrator.wav"
    assert calls[3]["prompt_wav_path"].endswith(".line-1.wav")
    assert calls[3]["prompt_text"] == "two"
    assert results[0]["dialogue_line_spans"] == [
        [0.0, 1.0],
        [1.0, 2.0],
        [2.0, 3.0],
        [3.0, 4.0],
    ]
    assert not list(tmp_path.glob("*.line-*.wav"))

    engine.synthesize_line(
        {"spoken_text": "fallback", "speaker": {"voice_path": "/voices/other.wav"}}
    )
    assert calls[-1]["reference_wav_path"] == "/voices/other.wav"
    assert "prompt_wav_path" not in calls[-1]


def test_voxcpm2_normalizes_unicode_punctuation_for_the_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VOXCPM_INFERENCE_TIMESTEPS", raising=False)
    calls = []

    class FakeModel:
        tts_model = types.SimpleNamespace(sample_rate=48_000)

        def generate(self, **kwargs):
            calls.append(kwargs)
            return np.zeros(48_000, dtype=np.float32)

    engine = VoxCPM2Engine()
    engine.model = FakeModel()
    requests = [
        _request("first", ("Hello — world…", "(flustered) Then more…", "Final."))
    ]
    requests[0]["dialogue_contents"][0]["speaker"]["transcript"] = "“Ref” — one…"

    asyncio.run(engine.render_batch(requests))

    assert [call["text"] for call in calls] == [
        "Hello --- world...",
        "(flustered) Then more...",
        "Final.",
    ]
    assert calls[0]["prompt_wav_path"] == "/voices/narrator.wav"
    assert calls[0]["prompt_text"] == '"Ref" --- one...'
    assert "prompt_wav_path" not in calls[1]
    assert calls[2]["prompt_wav_path"].endswith(".line-1.wav")
    assert calls[2]["prompt_text"] == "Then more..."


def test_voxcpm2_longform_line_prompt_normalizes_unicode_punctuation():
    speaker = {"voice_path": "/voices/narrator.wav", "transcript": "“Ref” — one…"}
    plain = {"spoken_text": "Hello — world…", "speaker": speaker}
    _, controlled, audible_text, prompt = VoxCPM2LongformEngine._line_prompt(plain, {})
    assert controlled is False
    assert audible_text == "Hello --- world..."
    assert prompt == ("/voices/narrator.wav", '"Ref" --- one...')

    controlled_line = {"spoken_text": "(flustered) Hello — world…", "speaker": speaker}
    _, controlled, audible_text, prompt = VoxCPM2LongformEngine._line_prompt(controlled_line, {})
    assert controlled is True
    assert audible_text == "Hello --- world..."
    assert prompt is None


def test_voxcpm2_longform_build_prompt_normalizes_spoken_text(tmp_path, monkeypatch):
    seen = []

    def fake_build_voxcpm2_prompt(hf_config, tokenizer, split_map, text,
                                  ref_audio=None, ref_sr=None, ref_text=None):
        seen.append({"text": text, "ref_text": ref_text})
        return {"prompt_token_ids": [1], "additional_information": {}}

    for name in (
        "vllm_omni",
        "vllm_omni.model_executor",
        "vllm_omni.model_executor.models",
        "vllm_omni.model_executor.models.voxcpm2",
        "vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules[
        "vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker"
    ].build_voxcpm2_prompt = fake_build_voxcpm2_prompt

    reference = tmp_path / "reference.wav"
    _save_wav(str(reference), np.zeros(100), 100)
    continuation = tmp_path / "continuation.wav"
    _save_wav(str(continuation), np.zeros(100), 100)

    engine = VoxCPM2LongformEngine()
    engine.tokenizer = object()
    engine.split_map = {}
    engine.model = types.SimpleNamespace(
        engine=types.SimpleNamespace(stage_vllm_configs=[
            types.SimpleNamespace(model_config=types.SimpleNamespace(hf_config="hf-config"))
        ])
    )
    line = {"spoken_text": "Hello — world…", "speaker": {"voice_path": str(reference)}}

    engine.build_prompt(line, prompt_wav_path=str(continuation),
                        prompt_text='"Ref" --- one...')

    assert seen[0] == {"text": "Hello --- world...", "ref_text": None}
    assert seen[1] == {"text": "Hello --- world...", "ref_text": '"Ref" --- one...'}
    assert seen[2] == {"text": "Hello --- world...", "ref_text": None}


def test_moss_ttsd_batches_complete_scripts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MOSS_TTSD_BATCH_SIZE", "2")
    seen = []

    class FakeEngine(MossTtsdEngine):
        def prepare_request(self, request):
            return PreparedRequest(
                output_path=tmp_path / f"{request['first_words']}.wav",
                conversation=request["first_words"],
            )

        def synthesize_batch(self, prepared):
            seen.append([item.conversation for item in prepared])
            return [np.zeros(24_000) for _ in prepared]

        def write_audio(self, path, _audio):
            _save_wav(str(path), np.zeros(24_000), 24_000)

    results = asyncio.run(FakeEngine().render_batch(
        [
            _request("first", ("one",)),
            _request("second", ("two",)),
            _request("third", ("three",)),
        ]
    ))

    assert seen == [["first", "second"], ["third"]]
    assert [result["wav"] for result in results] == [
        "first.wav",
        "second.wav",
        "third.wav",
    ]


def test_moss_ttsd_normalizes_text_and_coalesces_same_speaker_turns(monkeypatch):
    seen = {}

    class FakeProcessor:
        model_config = types.SimpleNamespace(sampling_rate=24_000)

        def encode_audios_from_wav(self, _wavs, *, sampling_rate):
            assert sampling_rate == 24_000
            return ["prompt-audio"]

        def build_user_message(self, **kwargs):
            seen.update(kwargs)
            return kwargs

        def build_assistant_message(self, **kwargs):
            return kwargs

    class FakeEngine(MossTtsdEngine):
        def load_model(self):
            return object(), FakeProcessor()

        def _reference_audio(self, path):
            return np.zeros((1, 1)), f"codes-{path}"

    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(cat=lambda values, dim: np.concatenate(values, axis=dim)),
    )
    first = {
        "authored_name": "first",
        "voice_path": "/voices/first.wav",
        "transcript": "“Reference”—one…",
    }
    second = {
        "authored_name": "second",
        "voice_path": "/voices/second.wav",
        "transcript": "“Reference two”.",
    }
    alias = dict(first, authored_name="alias", effect="telephone")
    FakeEngine().prepare_request(
        {
            "first_words": "test",
            "dialogue_contents": [
                {"type": "line", "speaker": first, "spoken_text": "“One”—here."},
                {"type": "line", "speaker": alias, "spoken_text": "Then… there."},
                {"type": "line", "speaker": second, "spoken_text": "“Two”."},
                {"type": "line", "speaker": first, "spoken_text": "Three."},
            ],
        }
    )

    assert seen["text"] == (
        '[S1] "Reference"---one... [S2] "Reference two". '
        '[S1] "One"---here. Then... there. [S2] "Two". [S1] Three.'
    )
    assert seen["reference"] == ["codes-/voices/first.wav", "codes-/voices/second.wav"]


def test_speaker_slots_distinguish_path_and_gain_only():
    slots = SpeakerSlots()
    first = {"voice_path": "/voices/a.wav", "authored_name": "A"}
    assert slots.assign(first) == 0
    assert slots.assign(dict(first, authored_name="B", gain=0, effect="telephone")) == 0
    louder = dict(first, gain=3.0)
    other = dict(first, voice_path="/voices/b.wav")
    assert slots.assign(louder) == 1
    assert slots.assign(other) == 2
    assert slots.assign(first) == 0
    assert slots.references == [first, louder, other]


def test_moss_ttsd_accepts_empty_scripts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = asyncio.run(MossTtsdEngine().render_batch(
        [{"first_words": "empty", "dialogue_contents": []}]
    ))

    assert results == [
        {"wav": artifact_name({"first_words": "empty", "dialogue_contents": []})}
    ]
    with wave.open(results[0]["wav"], "rb") as source:
        assert source.getframerate() == 24_000
        assert source.getnframes() == 0


def test_new_engine_examples_enable_gpu_and_persistent_model_cache():
    root = Path(__file__).resolve().parents[1] / "tts_engines"
    zonos = load_proxy_tts_configs(root / "zonos" / "tts.toml.example")["zonos"]
    chatterbox = load_proxy_tts_configs(root / "chatterbox" / "tts.toml.example")[
        "chatterbox"
    ]
    voxcpm2 = load_proxy_tts_configs(root / "voxcpm2" / "tts.toml.example")["voxcpm2"]
    voxcpm2_longform = load_proxy_tts_configs(
        root / "voxcpm2_longform" / "tts.toml.example"
    )["voxcpm2_longform"]
    moss_ttsd = load_proxy_tts_configs(root / "moss_ttsd" / "tts.toml.example")[
        "moss-ttsd"
    ]
    drama3 = load_proxy_tts_configs(root / "drama3" / "tts.toml.example")["drama3"]

    for config in (zonos, chatterbox, voxcpm2, voxcpm2_longform, moss_ttsd, drama3):
        assert config.devices == ("nvidia.com/gpu=all",)
        assert config.ipc == "host"
        assert config.environment["HF_HOME"] == "/models/huggingface"
        assert config.mounts[0].target == "/models/huggingface"
        assert not config.mounts[0].read_only
    assert zonos.environment["ZONOS_MODEL"] == "Zyphra/Zonos-v0.1-transformer"
    assert voxcpm2.environment["VOXCPM_MODEL"] == "openbmb/VoxCPM2"
    assert voxcpm2_longform.environment["VOXCPM_MODEL"] == "openbmb/VoxCPM2"
    assert moss_ttsd.environment["MOSS_TTSD_BATCH_SIZE"] == "10"
    assert drama3.environment["D3_MODEL"] == "fishaudio/drama-3"
    assert "CUDA_VISIBLE_DEVICES" not in drama3.environment
