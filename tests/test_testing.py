from __future__ import annotations

import asyncio
import os
from pathlib import Path
import re
import time

import numpy as np
import pytest
from carthage.dependency_injection import AsyncInjector

from radio_drama.config import ProductionConfig
from radio_drama.dialogue import DialogueAudio, DialogueLine, ScriptRenderRequest, SpeakerVoiceReference
from radio_drama.forced_alignment import copy_dialogue_contents
from radio_drama.init import radio_drama_injector
from radio_drama.qwen_tts import QwenTtsResource
from radio_drama.rendering import (
    BackendTtsResult,
    DialogueLineTiming,
    RenderResult,
    ScriptRenderResult,
    ScriptTiming,
)
from radio_drama.testing import CachedQwenTtsResource
from radio_drama.testing import CachedVibeVoiceResource
from radio_drama.testing import CachedForcedAlignmentResource
from radio_drama.forced_alignment import AlignmentResult, AlignedClause, fill_start_positions_from_timing

from phase1_helpers import PlaceholderAudioPlan
from phase1_helpers import make_async_injector as shared_make_async_injector
from phase1_helpers import request_from_normalized_script


REPO_ROOT = Path(__file__).resolve().parents[1]
VOICE_DIR = REPO_ROOT / "voices"
_TEST_SPEAKER_LINE_RE = re.compile(r"^Speaker\s+(\d+)\s*:\s*(.*)$")


async def _make_async_injector(config: ProductionConfig) -> tuple:
    return await shared_make_async_injector(config)


def _request_from_normalized_script(
    normalized_script: str,
    voice_samples: tuple[str, ...],
    *,
    first_words: str = "",
) -> ScriptRenderRequest:
    return request_from_normalized_script(
        normalized_script,
        voice_samples,
        first_words=first_words,
    )


class FakeCachedVibeVoiceResource(CachedVibeVoiceResource):
    sample_rate = 24000

    def __init__(self, native_frame_count: int = 1200, **kwargs) -> None:
        super().__init__(**kwargs)
        self.native_frame_count = native_frame_count
        self.native_call_count = 0

    def _render_batch_native_sync(self, batch):
        self.native_call_count += 1
        return [
            np.full(self.native_frame_count, fill_value=index + 1, dtype=np.float32)
            for index, _ in enumerate(batch)
        ]


class FakeCachedQwenTtsResource(CachedQwenTtsResource):
    sample_rate = 24000

    def __init__(self, native_frame_count: int = 1200, **kwargs) -> None:
        super().__init__(**kwargs)
        self.native_frame_count = native_frame_count
        self.native_call_count = 0

    def _render_batch_native_sync(self, batch):
        self.native_call_count += 1
        return [
            np.full(self.native_frame_count, fill_value=index + 1, dtype=np.float32)
            for index, _ in enumerate(batch)
        ]


class FakeCachedQwenTimedTtsResource(CachedQwenTtsResource):
    sample_rate = 24000

    def __init__(self, native_frame_count: int = 1200, **kwargs) -> None:
        super().__init__(**kwargs)
        self.native_frame_count = native_frame_count
        self.native_call_count = 0

    def _render_batch_native_sync(self, batch):
        self.native_call_count += 1
        results: list[BackendTtsResult] = []
        for index, registration in enumerate(batch):
            line_count = len(registration.request.dialogue_lines)
            if line_count == 0:
                positions: tuple[float, ...] = ()
            else:
                positions = tuple(float(i) * 0.5 for i in range(line_count))
            results.append(
                BackendTtsResult(
                    audio=np.full(self.native_frame_count, fill_value=index + 1, dtype=np.float32),
                    sample_rate=self.sample_rate,
                    timing=ScriptTiming(
                        tuple(
                            DialogueLineTiming(
                                start,
                                positions[position_index + 1]
                                if position_index + 1 < len(positions)
                                else start + 0.5,
                            )
                            for position_index, start in enumerate(positions)
                        )
                    ),
                )
            )
        return results


class FakeCachedForcedAlignmentResource(CachedForcedAlignmentResource):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.live_call_count = 0

    async def _live_align(self, request):
        self.live_call_count += 1
        return AlignmentResult(None, tuple(
            AlignedClause(text, index * .5, index * .5)
            for index, text in enumerate(request.transcript.splitlines())
        ))


def test_cached_vibevoice_resource_replays_cached_metadata(
    cached_vibevoice_resource_factory,
    tmp_path: Path,
):
    config = ProductionConfig(output_sample_rate=48000, output_channels=2)
    request = _request_from_normalized_script("Speaker 1: Hello there.", ("anna.wav",))
    cache_dir = tmp_path / "cache"

    async def runner():
        injector, ainjector = await _make_async_injector(config)
        try:
            live_resource = await cached_vibevoice_resource_factory(
                ainjector,
                mode="live",
                cache_dir=cache_dir,
                resource_type=FakeCachedVibeVoiceResource,
                native_frame_count=1200,
            )
            live_registration = await live_resource.register_request(request)
            live_result = await live_registration.render()

            cache_resource = await cached_vibevoice_resource_factory(
                ainjector,
                mode="cache",
                cache_dir=cache_dir,
                resource_type=FakeCachedVibeVoiceResource,
                native_frame_count=1200,
            )
            cache_registration = await cache_resource.register_request(request)
            cache_result = await cache_registration.render()
            return live_resource, live_result, cache_resource, cache_result
        finally:
            injector.close()

    live_resource, live_result, cache_resource, cache_result = asyncio.run(runner())
    assert live_resource.native_call_count == 1
    assert cache_resource.native_call_count == 0
    assert live_result.audio.shape == (2400, 2)
    assert cache_result.audio.shape == (2400, 2)
    assert np.array_equal(live_result.audio, cache_result.audio)


def test_cache_read_touches_artifact_mtimes(tmp_path: Path):
    """Reading a generic {wav,.meta} cache item must refresh its mtimes.

    The shared cache resolves artifacts directly instead of via
    ``CacheCollection.find()``, so a read-time touch is what keeps used
    entries discoverable by mtime (recently-hot).
    """
    import json

    import soundfile as sf
    from radio_drama.cache import CacheCollection
    from radio_drama.tts_cache import CachedTtsRequest

    request = _request_from_normalized_script("Speaker 1: Hello there.", ("anna.wav",))
    collection = CacheCollection("vibevoice", tmp_path / "cache")
    key = collection.key_for(request)
    wav = collection.path_for_subtype(key, "wav")
    meta = collection.path_for_subtype(key, "meta")
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(wav, np.ones(2400, dtype=np.float32), 24000)
    meta.write_text(json.dumps({
        "sample_rate": 24000,
        "frame_count": 2400,
        "channels": 1,
        "alignment_key": None,
        "timing_format_version": 2,
        "mark_alignment_key": None,
        "dialogue_mark_offsets": [],
        "dialogue_mark_timings": None,
        "dialogue_line_spans": None,
    }), encoding="utf-8")

    class FakeResource:
        cache_collection_name = "vibevoice"
        cache_manager = {"vibevoice": collection}

    registration = CachedTtsRequest(resource=FakeResource(), request=request)

    stale = time.time() - 1_000_000
    os.utime(wav, (stale, stale))
    os.utime(meta, (stale, stale))

    result = registration._load_cached()
    assert result is not None
    # The .meta is the per-item "used" marker, so a read refreshes it.
    assert meta.stat().st_mtime > stale, "meta not touched on cache read"
    # The .wav mtime anchors _audio_identity(); a read must NOT refresh it,
    # or cached alignment would look like a re-render and be dropped.
    assert wav.stat().st_mtime <= stale, "wav mtime must stay stable across a read"


def test_cached_vibevoice_resource_skips_when_cache_is_missing(
    cached_vibevoice_resource_factory,
    tmp_path: Path,
):
    config = ProductionConfig(output_sample_rate=48000, output_channels=2)
    request = _request_from_normalized_script("Speaker 1: Missing cache entry.", ("anna.wav",))

    async def runner():
        injector, ainjector = await _make_async_injector(config)
        try:
            resource = await cached_vibevoice_resource_factory(
                ainjector,
                mode="cache",
                cache_dir=tmp_path / "cache",
                resource_type=FakeCachedVibeVoiceResource,
            )
            registration = await resource.register_request(request)
            await registration.render()
        finally:
            injector.close()

    with pytest.raises(pytest.skip.Exception):
        asyncio.run(runner())


def test_cached_qwen_resource_replays_cached_metadata(
    cached_qwen_resource_factory,
    tmp_path: Path,
):
    config = ProductionConfig(output_sample_rate=48000, output_channels=2)
    request = _request_from_normalized_script(
        "Speaker 1: Hello there.\nSpeaker 2: General Kenobi.",
        ("anna.wav", "ben.wav"),
    )
    cache_dir = tmp_path / "cache"

    async def runner():
        injector, ainjector = await _make_async_injector(config)
        try:
            live_resource = await cached_qwen_resource_factory(
                ainjector,
                mode="live",
                cache_dir=cache_dir,
                resource_type=FakeCachedQwenTtsResource,
                native_frame_count=1200,
            )
            live_registration = await live_resource.register_request(request)
            live_result = await live_registration.render()

            cache_resource = await cached_qwen_resource_factory(
                ainjector,
                mode="cache",
                cache_dir=cache_dir,
                resource_type=FakeCachedQwenTtsResource,
                native_frame_count=1200,
            )
            cache_registration = await cache_resource.register_request(request)
            cache_result = await cache_registration.render()
            return live_resource, live_result, cache_resource, cache_result
        finally:
            injector.close()

    live_resource, live_result, cache_resource, cache_result = asyncio.run(runner())
    assert live_resource.native_call_count == 1
    assert cache_resource.native_call_count == 0
    assert live_result.audio.shape == (2400, 2)
    assert cache_result.audio.shape == (2400, 2)
    assert np.array_equal(live_result.audio, cache_result.audio)


def test_cached_qwen_resource_skips_when_cache_is_missing(
    cached_qwen_resource_factory,
    tmp_path: Path,
):
    config = ProductionConfig(output_sample_rate=48000, output_channels=2)
    request = _request_from_normalized_script("Speaker 1: Missing cache entry.", ("anna.wav",))

    async def runner():
        injector, ainjector = await _make_async_injector(config)
        try:
            resource = await cached_qwen_resource_factory(
                ainjector,
                mode="cache",
                cache_dir=tmp_path / "cache",
                resource_type=FakeCachedQwenTtsResource,
            )
            registration = await resource.register_request(request)
            await registration.render()
        finally:
            injector.close()

    with pytest.raises(pytest.skip.Exception):
        asyncio.run(runner())


def test_cached_qwen_resource_replays_native_timing_metadata(
    cached_qwen_resource_factory,
    tmp_path: Path,
):
    config = ProductionConfig(output_sample_rate=48000, output_channels=2)
    request = _request_from_normalized_script(
        "Speaker 1: Hello there.\nSpeaker 2: General Kenobi.",
        ("anna.wav", "ben.wav"),
    )
    cache_dir = tmp_path / "cache"

    async def runner():
        injector, ainjector = await _make_async_injector(config)
        try:
            live_resource = await cached_qwen_resource_factory(
                ainjector,
                mode="live",
                cache_dir=cache_dir,
                resource_type=FakeCachedQwenTimedTtsResource,
                native_frame_count=1200,
            )
            live_registration = await live_resource.register_request(request)
            live_result = await live_registration.render()

            cache_resource = await cached_qwen_resource_factory(
                ainjector,
                mode="cache",
                cache_dir=cache_dir,
                resource_type=FakeCachedQwenTimedTtsResource,
                native_frame_count=1200,
            )
            cache_registration = await cache_resource.register_request(request)
            cache_result = await cache_registration.render()
            return live_resource, live_result, cache_resource, cache_result
        finally:
            injector.close()

    live_resource, live_result, cache_resource, cache_result = asyncio.run(runner())
    assert live_resource.native_call_count == 1
    assert cache_resource.native_call_count == 0
    assert isinstance(live_result, ScriptRenderResult)
    assert isinstance(cache_result, ScriptRenderResult)
    assert live_result.timing == ScriptTiming(
        (DialogueLineTiming(0.0, 0.5), DialogueLineTiming(0.5, 1.0))
    )
    assert cache_result.timing == live_result.timing


def test_cached_alignment_resource_replays_cached_metadata(
    cached_alignment_resource_factory,
    tmp_path: Path,
):
    config = ProductionConfig(output_sample_rate=48000, output_channels=2)
    speaker = SpeakerVoiceReference(
        authored_name="Anna",
        voice_name="anna.wav",
        resolved_path=Path("anna.wav"),
    )
    contents = [
        DialogueLine(speaker=speaker, spoken_text="Hello there."),
        DialogueAudio(audio_plan=PlaceholderAudioPlan()),
        DialogueLine(speaker=speaker, spoken_text="General Kenobi."),
    ]
    result = RenderResult(audio=np.zeros((128, 2), dtype=np.float32))
    cache_dir = tmp_path / "forced-alignment-cache"

    async def runner():
        injector, ainjector = await _make_async_injector(config)
        try:
            live_resource = await cached_alignment_resource_factory(
                ainjector,
                mode="live",
                cache_dir=cache_dir,
                resource_type=FakeCachedForcedAlignmentResource,
            )
            live_contents = fill_start_positions_from_timing(contents, await live_resource.script_timing(contents, result))

            cache_resource = await cached_alignment_resource_factory(
                ainjector,
                mode="cache",
                cache_dir=cache_dir,
                resource_type=FakeCachedForcedAlignmentResource,
            )
            cache_contents = fill_start_positions_from_timing(contents, await cache_resource.script_timing(contents, result))
            return live_resource, live_contents, cache_resource, cache_contents
        finally:
            injector.close()

    live_resource, live_contents, cache_resource, cache_contents = asyncio.run(runner())
    assert live_resource.live_call_count == 1
    assert cache_resource.live_call_count == 0
    assert [content.start_pos for content in live_contents] == [0.0, 0.25, 0.5]
    assert [content.start_pos for content in cache_contents] == [0.0, 0.25, 0.5]


def test_cached_alignment_resource_skips_when_cache_is_missing(
    cached_alignment_resource_factory,
    tmp_path: Path,
):
    config = ProductionConfig(output_sample_rate=48000, output_channels=2)
    speaker = SpeakerVoiceReference(
        authored_name="Anna",
        voice_name="anna.wav",
        resolved_path=Path("anna.wav"),
    )
    contents = [DialogueLine(speaker=speaker, spoken_text="Hello there.")]
    result = RenderResult(audio=np.zeros((128, 2), dtype=np.float32))

    async def runner():
        injector, ainjector = await _make_async_injector(config)
        try:
            resource = await cached_alignment_resource_factory(
                ainjector,
                mode="cache",
                cache_dir=tmp_path / "forced-alignment-cache",
                resource_type=FakeCachedForcedAlignmentResource,
            )
            await resource.script_timing(contents, result)
        finally:
            injector.close()

    with pytest.raises(pytest.skip.Exception):
        asyncio.run(runner())


@pytest.mark.live
def test_cached_vibevoice_resource_supports_live_then_cache_modes(
    cached_vibevoice_resource_factory,
    tmp_path: Path,
):
    config = ProductionConfig(
        voice_directory=VOICE_DIR,
        output_sample_rate=48000,
        output_channels=2,
        device="cuda",
    )
    request = _request_from_normalized_script(
        (
            "Speaker 1: This test should populate metadata in live mode.\n"
            "Speaker 2: Then cache mode should replay the structural result."
        ),
        (
            str(VOICE_DIR / "chandra.wav"),
            str(VOICE_DIR / "david.wav"),
        ),
    )
    cache_dir = tmp_path / "live-cache"

    async def runner():
        injector, ainjector = await _make_async_injector(config)
        try:
            live_resource = await cached_vibevoice_resource_factory(
                ainjector,
                mode="live",
                cache_dir=cache_dir,
            )
            live_registration = await live_resource.register_request(request)
            live_result = await live_registration.render()

            cache_resource = await cached_vibevoice_resource_factory(
                ainjector,
                mode="cache",
                cache_dir=cache_dir,
            )
            cache_registration = await cache_resource.register_request(request)
            cache_result = await cache_registration.render()
            return live_result, cache_result
        finally:
            injector.close()

    live_result, cache_result = asyncio.run(runner())
    assert live_result.audio.shape[0] > 0
    assert live_result.audio.shape[1] == 2
    assert cache_result.audio.shape == live_result.audio.shape
    assert np.array_equal(live_result.audio, cache_result.audio)
    assert any(cache_dir.glob("*.json"))


@pytest.mark.live
def test_cached_qwen_resource_supports_live_then_cache_modes(
    cached_qwen_resource_factory,
    tmp_path: Path,
):
    config = ProductionConfig(
        voice_directory=VOICE_DIR,
        output_sample_rate=48000,
        output_channels=2,
        device="cuda",
    )
    request = _request_from_normalized_script(
        (
            "Speaker 1: This test should populate metadata in live mode.\n"
            "Speaker 2: Then cache mode should replay the structural result."
        ),
        (
            str(VOICE_DIR / "chandra.wav"),
            str(VOICE_DIR / "david.wav"),
        ),
    )
    cache_dir = tmp_path / "live-qwen-cache"

    async def runner():
        injector, ainjector = await _make_async_injector(config)
        try:
            live_resource = await cached_qwen_resource_factory(
                ainjector,
                mode="live",
                cache_dir=cache_dir,
            )
            live_registration = await live_resource.register_request(request)
            live_result = await live_registration.render()

            cache_resource = await cached_qwen_resource_factory(
                ainjector,
                mode="cache",
                cache_dir=cache_dir,
            )
            cache_registration = await cache_resource.register_request(request)
            cache_result = await cache_registration.render()
            return live_result, cache_result
        finally:
            injector.close()

    live_result, cache_result = asyncio.run(runner())
    assert live_result.audio.shape[0] > 0
    assert live_result.audio.shape[1] == 2
    assert cache_result.audio.shape == live_result.audio.shape
    assert np.array_equal(live_result.audio, cache_result.audio)
    assert any(cache_dir.glob("*.json"))
