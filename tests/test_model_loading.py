"""Check cold runtime initialization in a fresh interpreter."""
import subprocess
import sys

import builtins
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("aligner", [False, True])
def test_qwen_alignment_imports_under_startup_lock(monkeypatch, aligner):
    from radio_drama import model_loading
    from radio_drama.forced_alignment.qwen import QwenAlignmentResource

    processor = Mock()
    asr = Mock()
    alignment = Mock()
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoProcessor=processor,
        Qwen3ASRForConditionalGeneration=asr,
        Qwen3ASRForTokenClassification=alignment,
    ))
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if name == "transformers":
            assert model_loading._MODEL_LOAD_LOCK.locked()
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    resource = SimpleNamespace(config=SimpleNamespace(
        qwen_asr_model="asr", qwen_alignment_model="alignment", resolved_device="cpu",
    ))
    QwenAlignmentResource._load(resource, aligner=aligner)
    model_type = alignment if aligner else asr
    model_type.from_pretrained.assert_called_once()
    processor.from_pretrained.assert_called_once_with("alignment" if aligner else "asr")


def test_cached_qwen_prompt_imports_under_startup_lock(monkeypatch):
    from radio_drama import model_loading
    from radio_drama.qwen_tts import QwenTtsResource

    prompt_type = object()
    monkeypatch.setitem(sys.modules, "qwen_tts", SimpleNamespace(VoiceClonePromptItem=prompt_type))
    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if name == "qwen_tts":
            assert model_loading._MODEL_LOAD_LOCK.locked()
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    resource = SimpleNamespace(_load_lock=RLock(), _voice_clone_prompt_item_type=None)
    assert QwenTtsResource._voice_clone_prompt_item_cls(resource) is prompt_type


def test_model_load_initializes_dynamo_before_inference():
    # Other tests import Transformers and hide the cold-start import race.
    result = subprocess.run(
        [sys.executable, "-c", """
import sys
from radio_drama.model_loading import shared_model_load

assert 'torch._dynamo' not in sys.modules
with shared_model_load():
    import torch
    assert 'torch._dynamo' in sys.modules
    assert not torch._dynamo.__spec__._initializing
    assert callable(torch._dynamo.disable)
"""],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
