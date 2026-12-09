from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import AsyncIterator, TYPE_CHECKING, Literal, Mapping, Protocol, Sequence

import yaml
from carthage.dependency_injection import (
    AsyncInjectable,
    ExistingProvider,
    InjectionFailed,
    InjectionKey,
    inject,
)

from .audio import AudioPlan, ComposeAudioPlan, SUPPORTED_AUDIO_EXTENSIONS
from .config import ProductionConfig
from .expressions import validate_expression
from .planning import AudioAttrValue, PRODUCTION_PLANNING_INJECTOR_KEY, PlanningNode
from .rendering import BackendTtsResult, RenderResult, ScriptRenderResult, ScriptTiming


if TYPE_CHECKING:
    from .document import (
        DocumentNode,
        ScriptNode,
        SpeakerMapNode,
        TextNode,
    )


_SPEAKER_LINE_RE = re.compile(r"^([^:\n]+?)\s*:\s*(.*)$")


def parse_speaker_selector(selector: str) -> tuple[str, str]:
    """Split a speaker selector into a source letter and a speaker name.

    ``Sam`` selects TTS speech, ``~Sam`` the recording declared with
    ``speaker="Sam"``, and ``a~Sam`` the recording declared with
    ``source="a"``. The source letter is a single character and need not
    match the speaker name.
    """
    letter, separator, name = selector.partition("~")
    if not separator:
        return "", selector.strip()
    letter = letter.strip().lower()
    name = name.strip()
    if "~" in name:
        raise ValueError(
            f"Speaker selector {selector!r} contains more than one '~'"
        )
    if letter and (len(letter) != 1 or letter in {":", " "}):
        raise ValueError(
            f"Recording source in speaker selector {selector!r} must be a single letter"
        )
    return letter, name


class RegisteredTtsRequest(Protocol):
    """A cache-mediated request with replayable streaming and completed audio.

    ``render_stream()`` yields production-format audio from the beginning for
    each caller. Concurrent stream readers share one streaming attempt, consume
    independently, and do not stop cache filling when they leave early. Failed
    attempts may be retried from the beginning.

    A completed result may satisfy either method. With a streaming backend,
    calling ``render_stream()`` during an unfinished batch starts streaming
    independently rather than waiting for that batch. Existing stream readers
    finish their own attempt even if another attempt completes first. Successful
    attempts establish one persistent cached result for subsequent calls; winner
    selection and what existing batch waiters receive are implementation details.
    Streaming and batch audio are assumed suitable for the same cache entry,
    without guarantees of identical samples or model quality. Replay chunk
    boundaries and per-chunk timing are not promised. Cache hits and backends
    without streaming may supply one complete chunk.

    ``audio_available()`` checks for completed audio in memory or persistent
    cache without starting rendering or waiting. Partial streaming audio alone
    does not count. These guarantees belong to the cache, not direct backend use.
    """

    def audio_available(self) -> bool:
        ...

    async def render(self) -> ScriptRenderResult:
        ...

    def render_stream(self) -> AsyncIterator[RenderResult]:
        ...

    async def ensure_timing(
        self,
        contents: Sequence[ScriptEvent],
        result: ScriptRenderResult,
    ) -> ScriptTiming:
        ...


class BackendRegisteredTtsRequest(Protocol):
    """An uncached registration returned by a concrete TTS backend.

    A backend may additionally expose
    ``render_stream() -> AsyncIterator[BackendTtsResult]`` yielding successive
    native-format chunks. The shared cache handles replay, concurrent callers,
    conversion, and fallback for backends without this optional method.
    Streaming backends must accept overlapping batch and streaming calls for the
    same registration with independently consumable output: a stream must not
    merely join an unfinished batch. Internal model scheduling may serialize
    work. Backends need not implement replay, persistent winners, or availability.
    """

    async def render(self) -> BackendTtsResult:
        ...


class TtsResource(AsyncInjectable, ABC):
    """Backend-independent interface for production speech resources."""

    async def register_request(
        self,
        request: ScriptRenderRequest | None,
    ) -> RegisteredTtsRequest:
        """Resolve cached audio and queue a miss for lazy, batched generation."""

        from .tts_cache import CachedTtsRequest

        if request is not None and request.parameters and not self.supports_engine_parameters:
            raise ValueError("This TTS resource does not support engine parameters")

        return await CachedTtsRequest.register(
            resource=self,
            request=request or ScriptRenderRequest(dialogue_lines=[]),
        )

    supports_engine_parameters = False

    @property
    @abstractmethod
    def cache_collection_name(self) -> str:
        """Return the stable collection name used in audio cache filenames."""

    @abstractmethod
    async def register_backend_request(
        self,
        request: ScriptRenderRequest,
    ) -> BackendRegisteredTtsRequest:
        """Register an uncached request with the concrete backend."""


@dataclass(slots=True)
class SpeakerVoiceReference:
    """Resolved voice reference for one canonical speaker name."""

    authored_name: str
    voice_name: str
    resolved_path: Path
    transcript: str | None = None
    gain: float = 0.0
    effect_expression: str | None = None


@dataclass(slots=True)
class ScriptEvent:
    """One ordered authored event inside a script timeline.

    ``start_pos`` is measured in seconds in the rendered script timeline.
    It may remain ``NaN`` until alignment or backend-native script timing data
    resolves it.
    """

    start_pos: float = field(default=math.nan, kw_only=True)


@dataclass(slots=True)
class DialogueContent(ScriptEvent):
    """Script event that affects speech synthesis or forced alignment."""


@dataclass(slots=True)
class DialogueLine(DialogueContent):
    """Normalized dialogue stanza belonging to one resolved speaker."""

    speaker: SpeakerVoiceReference
    spoken_text: str
    handling: Literal["normal", "ignore", "special"] = "normal"
    # "tts" or the key of the selected <recording> declaration.
    source: str = "tts"
    node: DocumentNode | None = None
    # Python-string boundaries in spoken_text; order and duplicates are meaningful.
    mark_offsets: tuple[int, ...] = ()


@dataclass(slots=True)
class ScriptGap(DialogueContent):
    """Omitted-region boundary with source-tail and resynchronization policies.

    Explicit gaps request an alignment resynchronization; implicit gaps
    inserted at source transitions only affect slice boundaries. With
    ``include_audio`` the preceding slice runs through the next same-source
    line's aligned start (or the source end); without it the slice ends at
    the preceding line's aligned end.
    """

    label: str = ""
    reset_alignment: bool = True
    include_audio: bool = False


@dataclass(frozen=True, slots=True, init=False)
class ScriptRenderRequest:
    """Semantic render request sent to a speech resource.

    The request is also the stable cache identity for script-level speech
    output. It owns the semantic serialization used to derive stable cache
    filenames. The JSON helpers remain for reading legacy VibeVoice entries.
    """

    dialogue_contents: list[DialogueContent]
    first_words: str = ""
    parameters: Mapping[str, str | bool]

    def __init__(
        self,
        dialogue_contents: Sequence[DialogueContent] | None = None,
        *,
        dialogue_lines: Sequence[DialogueLine] | None = None,
        first_words: str = "",
        parameters: Mapping[str, str | bool] | None = None,
    ) -> None:
        if dialogue_contents is None:
            dialogue_contents = [] if dialogue_lines is None else list(dialogue_lines)
        elif dialogue_lines is not None:
            raise TypeError("Specify either dialogue_contents or dialogue_lines, not both")
        object.__setattr__(self, "dialogue_contents", list(dialogue_contents))
        object.__setattr__(self, "first_words", first_words)
        object.__setattr__(self, "parameters", dict(sorted((parameters or {}).items())))

    @property
    def dialogue_lines(self) -> list[DialogueLine]:
        return [
            content for content in self.dialogue_contents if isinstance(content, DialogueLine)
        ]

    def cache_first_words(self) -> str:
        """Return the human-authored cache label prior to filename sanitization."""

        label = " ".join(self.first_words.split()).strip()
        if not label:
            label = self._fallback_cache_label()
        return label[:40] or "empty-script"

    def cache_hash(self) -> str:
        """Return the stable semantic hash used for cache filenames."""

        payload = json.dumps(
            self.serialize_cache_request(),
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def validate_cache_hit(self, hit: Mapping[str, Path]) -> bool:
        """Validate the WAV/JSON pair used by the legacy VibeVoice cache."""

        return {"json", "wav"}.issubset(hit)

    def serialize_cache_request(self) -> dict[str, object]:
        """Return the stable request payload shared by both speech backends."""

        payload = {
            "dialogue_lines": [
                {
                    "speaker": line.speaker.authored_name,
                    "voice_name": line.speaker.voice_name,
                    "voice_path": str(line.speaker.resolved_path),
                    "spoken_text": line.spoken_text,
                    "handling": line.handling,
                    "source": line.source,
                }
                for line in self.dialogue_lines
            ],
            "first_words": self.first_words,
        }
        if self.parameters:
            payload["parameters"] = dict(self.parameters)
        return payload

    def build_cache_payload(self, **metadata: object) -> dict[str, object]:
        """Return the legacy VibeVoice JSON payload for a render result."""

        payload = self.serialize_cache_request()
        payload.update(metadata)
        return payload

    def _fallback_cache_label(self) -> str:
        for line in self.dialogue_lines:
            stripped_line = " ".join(line.spoken_text.split()).strip()
            if stripped_line:
                return stripped_line
        return ""


@dataclass(slots=True)
class DialogueAudio(ScriptEvent):
    """Inline zero-duration audio insertion point within a script."""

    audio_plan: AudioPlan


@inject(config=ProductionConfig)
class SpeakerMapPlan(PlanningNode):
    """Validated speaker map with canonical lookup into resolved voice files."""

    def __init__(self, node: SpeakerMapNode, **kwargs) -> None:
        super().__init__(node=node, **kwargs)
        self._voices_by_key: dict[str, SpeakerVoiceReference] = {}

    async def async_ready(self):
        """Parse YAML, validate entries, and resolve voice references."""

        loaded = yaml.safe_load(self.node.normalized_text_content)
        if not isinstance(loaded, dict):
            raise self.document_error(
                "The <speaker-map> YAML must be a mapping of speaker names to voice names"
            )
        if not loaded:
            raise self.document_error("The <speaker-map> did not define any speakers")

        voices_by_key: dict[str, SpeakerVoiceReference] = {}
        for speaker_name, speaker_value in loaded.items():
            if not isinstance(speaker_name, str):
                raise self.document_error("Speaker names in <speaker-map> must be strings")
            voice_reference = self._parse_speaker_value(speaker_name, speaker_value)
            normalized_speaker = voice_reference.authored_name
            key = normalized_speaker.lower()
            if key in voices_by_key:
                raise self.document_error(
                    f"Speaker {speaker_name!r} is defined more than once in <speaker-map>"
                )
            voices_by_key[key] = voice_reference

        self._voices_by_key = voices_by_key
        production_injector = await self.ainjector.get_instance_async(
            PRODUCTION_PLANNING_INJECTOR_KEY
        )
        try:
            production_injector.add_provider(self)
        except ExistingProvider as exc:
            raise self.document_error("A <production> may contain only one <speaker-map>") from exc
        return await super().async_ready()

    def _parse_speaker_value(
        self,
        speaker_name: str,
        speaker_value: object,
    ) -> SpeakerVoiceReference:
        if isinstance(speaker_value, str):
            speaker_value = {"ref": speaker_value}
        if not isinstance(speaker_value, dict):
            raise self.document_error(
                f"Voice reference for speaker {speaker_name!r} must be a string or mapping"
            )
        unknown_keys = set(speaker_value) - {"ref", "gain", "effect"}
        if unknown_keys:
            raise self.document_error(
                f"Speaker {speaker_name!r} may contain only ref, gain, and effect"
            )
        voice_name = speaker_value.get("ref")
        if not isinstance(voice_name, str) or not voice_name.strip():
            raise self.document_error(
                f"Speaker {speaker_name!r} ref must be a non-empty string"
            )
        gain_value = speaker_value.get("gain", 0.0)
        if isinstance(gain_value, bool) or not isinstance(gain_value, (int, float)):
            raise self.document_error(f"Speaker {speaker_name!r} gain must be a number")
        gain = float(gain_value)
        if not math.isfinite(gain):
            raise self.document_error(f"Speaker {speaker_name!r} gain must be finite")
        effect_expression = speaker_value.get("effect")
        if effect_expression is not None:
            if not isinstance(effect_expression, str) or not effect_expression.strip():
                raise self.document_error(
                    f"Speaker {speaker_name!r} effect must be a non-empty expression"
                )
            try:
                validate_expression(effect_expression)
            except (SyntaxError, ValueError) as exc:
                raise self.document_error(
                    f"Speaker {speaker_name!r} effect must be a valid expression: {exc}"
                ) from exc
            effect_expression = effect_expression.strip()
        normalized_speaker = speaker_name.strip()
        normalized_voice = voice_name.strip()
        if not normalized_speaker:
            raise self.document_error("Speaker names in <speaker-map> cannot be empty")
        return SpeakerVoiceReference(
            authored_name=normalized_speaker,
            voice_name=normalized_voice,
            resolved_path=self._resolve_voice_path(normalized_speaker, normalized_voice),
            gain=gain,
            effect_expression=effect_expression,
        )

    def lookup(self, speaker_name: str) -> SpeakerVoiceReference:
        return self._voices_by_key[speaker_name.strip().lower()]

    @property
    def voices_by_key(self) -> Mapping[str, SpeakerVoiceReference]:
        return self._voices_by_key

    def _resolve_voice_path(self, speaker_name: str, voice_name: str) -> Path:
        direct_candidates = [
            Path(voice_name).expanduser(),
            (self.config.resolved_voice_directory / voice_name).expanduser(),
        ]
        for candidate in direct_candidates:
            if candidate.is_file():
                return candidate

        voice_catalog = self._load_voice_catalog()
        candidate_keys = [
            voice_name,
            Path(voice_name).name,
            Path(voice_name).stem,
            voice_name.lower(),
            Path(voice_name).name.lower(),
            Path(voice_name).stem.lower(),
        ]
        for candidate in candidate_keys:
            resolved = voice_catalog.get(candidate)
            if resolved is not None:
                return resolved

        available = ", ".join(sorted({path.name for path in voice_catalog.values()}))
        raise self.document_error(
            f"Voice {voice_name!r} for speaker {speaker_name!r} was not found in "
            f"{self.config.resolved_voice_directory}. Available voices: {available}"
        )

    def _load_voice_catalog(self) -> dict[str, Path]:
        voice_directory = self.config.resolved_voice_directory
        if not voice_directory.is_dir():
            raise self.document_error(f"Voice directory does not exist: {voice_directory}")

        catalog: dict[str, Path] = {}
        for child in sorted(voice_directory.iterdir()):
            if not child.is_file() or child.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
                continue
            catalog.setdefault(child.name, child)
            catalog.setdefault(child.stem, child)
            catalog.setdefault(child.name.lower(), child)
            catalog.setdefault(child.stem.lower(), child)

        if not catalog:
            raise self.document_error(f"No supported voice files were found in {voice_directory}")
        return catalog

    async def render_node(self):
        return None


@inject(config=ProductionConfig)
class ScriptPlan(AudioPlan):
    """Plan for one script element and its eventual speech render request."""

    def __init__(self, node: ScriptNode, *, script_events=None, tts=None, **kwargs) -> None:
        super().__init__(node=node, **kwargs)
        self._prepared_events = None if script_events is None else list(script_events)
        self.tts = node.tts if tts is None else tts
        self.speaker_map_plan: SpeakerMapPlan | None = None
        self.script_events: list[ScriptEvent] = []
        self.ordered_speakers: list[SpeakerVoiceReference] = []
        self.render_request: ScriptRenderRequest | None = None
        self._registered_request = None

    def __repr__(self) -> str:
        line = self.node.location.line
        dialogue_lines = [
            content for content in self.dialogue_contents if isinstance(content, DialogueLine)
        ]
        first_words = self._preferred_first_words(dialogue_lines)
        if line is None:
            if first_words:
                return f"ScriptPlan(line=unknown, first_words={first_words!r})"
            return "ScriptPlan(line=unknown)"
        if first_words:
            return f"ScriptPlan(line={line}, first_words={first_words!r})"
        return f"ScriptPlan(line={line})"

    async def async_ready(self):
        """Normalize dialogue and prepare the base audio render path."""

        if self._prepared_events is None:
            self.speaker_map_plan = await self._require_speaker_map_plan()
            self.script_events = await self._parse_script_events()
        else:
            self.script_events = list(self._prepared_events)
        from .forced_alignment.projection import validate_mark_offsets
        for event in self.script_events:
            if isinstance(event, DialogueLine):
                validate_mark_offsets(event)
        dialogue_lines = [
            content for content in self.dialogue_contents if isinstance(content, DialogueLine)
        ]
        self.ordered_speakers = self._ordered_unique_speakers(dialogue_lines)
        if self._source_has_output("tts"):
            first_words = self._preferred_first_words(dialogue_lines)
            self.render_request = ScriptRenderRequest(
                dialogue_contents=list(self.dialogue_contents),
                first_words=first_words,
                parameters=self.node.tts_parameters,
            )
            await self.register_render_request()
        return await super().async_ready()

    async def _require_speaker_map_plan(self) -> SpeakerMapPlan:
        try:
            return await self.ainjector.get_instance_async(SpeakerMapPlan)
        except (InjectionFailed, KeyError):
            raise self.document_error(
                "A <script> requires a <speaker-map> to be planned before it"
            ) from None

    def _resolve_speaker_selector(
        self,
        selector: str,
        *,
        error_node: DocumentNode | None = None,
    ) -> tuple[SpeakerVoiceReference, str]:
        """Resolve a speaker selector to a voice reference and source key.

        Plain names select TTS; ``~Sam`` requires a recording declared with
        ``speaker="Sam"``; ``a~Sam`` requires one declared with
        ``source="a"`` and may name any mapped speaker.
        """
        try:
            letter, name = parse_speaker_selector(selector)
        except ValueError as exc:
            raise self.document_error(str(exc), node=error_node) from None
        if not name:
            raise self.document_error(
                f"Speaker selector {selector!r} must name a speaker",
                node=error_node,
            )
        try:
            speaker_ref = self.speaker_map_plan.lookup(name)
        except KeyError:
            raise self.document_error(
                f"Speaker {name!r} is not defined in the <speaker-map>",
                node=error_node,
            )
        if letter:
            recording = self.node.recording_by_source.get(letter)
            if recording is None:
                raise self.document_error(
                    f"Recording source {letter!r} has no "
                    "<recording source=...> declaration",
                    node=error_node,
                )
            return speaker_ref, recording.key
        if selector.strip().startswith("~"):
            recording = self.node.recording_by_speaker.get(name.lower())
            if recording is None:
                raise self.document_error(
                    f"Speaker {name!r} has no <recording speaker=...> declaration",
                    node=error_node,
                )
            return speaker_ref, recording.key
        return speaker_ref, "tts"

    async def register_render_request(self) -> None:
        try:
            resource = await self.ainjector.get_instance_async(
                InjectionKey(TtsResource, tts=self.tts)
            )
        except (InjectionFailed, KeyError):
            raise self.document_error(
                f"No TTS resource is configured for {self.tts!r}"
            ) from None
        self._registered_request = await resource.register_request(self.render_request)

    @property
    def registered_request(self) -> RegisteredTtsRequest | None:
        """Return the prepared speech registration, if this script has TTS audio."""
        return self._registered_request

    async def render_base_audio(self) -> RenderResult:
        if self._registered_request is None:
            return RenderResult.empty(channels=self.config.resolved_output_channels)
        return await self._registered_request.render()

    async def ensure_timing(self, contents, result):
        if self._registered_request is None:
            raise RuntimeError("An empty script has no timing request")
        return await self._registered_request.ensure_timing(contents, result)

    async def render_node(self) -> RenderResult:
        return await self.render_base_audio()

    async def layout_node(self) -> None:
        result = await self.render_base_audio()
        self.inner_last = self._frames_to_seconds(result.frame_count)
        self.advance = self.inner_last

    @property
    def dialogue_contents(self) -> list[DialogueContent]:
        return [content for content in self.script_events if isinstance(content, DialogueContent)]

    @property
    def dialogue_audios(self) -> list[DialogueAudio]:
        return [content for content in self.script_events if isinstance(content, DialogueAudio)]

    @classmethod
    async def from_node(cls, ainjector, node: ScriptNode, **kwargs) -> AudioPlan:
        node.tts
        script_plan = await ainjector(
            cls,
            node=node,
            attrs={} if node.element_children else None,
            **kwargs,
        )
        if node.element_children or script_plan.needs_source_slicing():
            return await script_plan.compose(attrs=type(script_plan).attrs_from_node(node))
        return script_plan

    async def compose(self, *, attrs: Mapping[str, AudioAttrValue]) -> AudioPlan:
        """Build selected source slices, applying caller's outer attributes once.

        Prepared callers construct the dry ScriptPlan with attrs={} and use this
        method only when they need composition. Marks alone do not split speech.
        """
        await self._write_recording_transcripts()
        if self.needs_source_slicing():
            return await type(self)._build_aligned_audio_plan(
                self.ainjector, self.node, self, attrs=attrs,
            )
        if attrs:
            return await self.ainjector(
                ComposeAudioPlan, node=self.node, audio_plans=[self], attrs=attrs,
            )
        return self

    async def _write_recording_transcripts(self) -> None:
        """Debug: write each declared <recording>'s ASR transcript beside its sound file.

        When the ``recording_transcript`` debug category is enabled, the full
        sound file of every declared recording is transcribed and the text is
        written to a ``.txt`` next to the sound file. Recordings are
        transcribed even when no line selects them, so the output never
        depends on slice selection.
        """
        if not self.config.debug_enabled("recording_transcript"):
            return
        recordings = self.node.recordings
        if not recordings:
            return
        from .debug import write_debug_message
        from .forced_alignment import ForcedAlignmentResource
        from .sound import SoundPlan

        resource = await self.ainjector.get_instance_async(ForcedAlignmentResource)
        transcribed: set[Path] = set()
        for recording in recordings:
            sound_plan = await self.ainjector(
                SoundPlan,
                node=recording,
                attrs=SoundPlan.attrs_from_node(recording),
            )
            sound_path = sound_plan.resolved_path
            key = sound_path.resolve()
            if key in transcribed:
                continue
            transcribed.add(key)
            audio = await sound_plan.normalized_audio()
            transcript = await resource.transcribe(
                audio,
                self.config.resolved_output_sample_rate,
                language=self.config.alignment_language,
            )
            transcript_path = sound_path.with_suffix(".txt")
            transcript_path.write_text(f"{transcript.text}\n", encoding="utf-8")
            write_debug_message(self.config, "recording_transcript", str(transcript_path))

    @classmethod
    async def _build_aligned_audio_plan(
        cls,
        ainjector,
        node: ScriptNode,
        script_plan: ScriptPlan,
        *,
        attrs: Mapping[str, AudioAttrValue],
    ) -> AudioPlan:
        from .forced_alignment import ScriptSlice

        sources = await cls._aligned_sources(ainjector, node, script_plan)
        audio_plans: list[AudioPlan] = []
        content_index = 0

        while content_index < len(script_plan.script_events):
            content = script_plan.script_events[content_index]
            if isinstance(content, DialogueAudio):
                audio_plans.append(content.audio_plan)
                content_index += 1
                continue
            if isinstance(content, ScriptGap):
                content_index += 1
                continue
            source = content.source
            aligned_script_source, marker_indexes = sources[source]
            if content.handling == "special":
                speaker_effect = content.speaker.effect_expression
                slice_attrs = ScriptSlice.attrs_from_node(content.node)
                audio_plans.append(
                    await ainjector(
                        ScriptSlice,
                        node=content.node,
                        attrs=slice_attrs,
                        speaker_effect_expression=speaker_effect,
                        aligned_script_source=aligned_script_source,
                        start_marker=marker_indexes[content_index],
                        end_marker=marker_indexes[content_index + 1],
                        name=content.spoken_text[:30] or content.speaker.authored_name,
                    )
                )
                content_index += 1
                continue
            if content.handling != "normal":
                content_index += 1
                continue
            end_index = script_plan.advance_normal_dialogue_slice_end(content_index, source)
            end_marker_index = script_plan.slice_end_marker_index(end_index, source)
            audio_plans.append(
                await ainjector(
                    ScriptSlice,
                    node=node,
                    attrs={},
                    aligned_script_source=aligned_script_source,
                    start_marker=marker_indexes[content_index],
                    end_marker=marker_indexes[end_marker_index],
                    name=cls._script_slice_name(script_plan.script_events, content_index),
                )
            )
            content_index = end_index

        if not audio_plans:
            return await ainjector(ComposeAudioPlan, node=node, audio_plans=[], attrs=attrs)
        return await ainjector(
            ComposeAudioPlan,
            node=node,
            audio_plans=audio_plans,
            attrs=attrs,
        )

    @classmethod
    async def _aligned_sources(cls, ainjector, node, script_plan):
        """Create only the source-local alignment graphs selected by output lines."""
        from .forced_alignment import AlignedScriptSource
        from .sound import SoundPlan

        sources = {}
        if script_plan._source_has_output("tts"):
            projection = list(script_plan.script_events)
            sources["tts"] = (
                await ainjector(
                    AlignedScriptSource,
                    node=node,
                    audio_provider=script_plan,
                    contents=projection,
                ),
                cls._projection_marker_indexes(script_plan.script_events, projection),
            )
        for recording in node.recordings:
            source_key = recording.key
            if not script_plan._source_has_output(source_key):
                continue
            recording_plan = await ainjector(
                SoundPlan, node=recording, attrs=SoundPlan.attrs_from_node(recording)
            )
            projection = script_plan.projection_for_source(source_key)
            sources[source_key] = (
                await ainjector(
                    AlignedScriptSource,
                    node=recording,
                    audio_provider=recording_plan,
                    contents=projection,
                ),
                cls._projection_marker_indexes(script_plan.script_events, projection),
            )
        return sources

    @staticmethod
    def _projection_marker_indexes(authored, projection):
        """Map authored boundaries to local projection marker indexes.

        A missing authored event intentionally maps to the next source-local
        boundary; source transitions therefore retain next-start slice ends.
        """
        local_by_id = {id(event): index for index, event in enumerate(projection)}
        indexes = []
        for boundary in range(len(authored) + 1):
            local = next(
                (local_by_id[id(event)] for event in authored[boundary:] if id(event) in local_by_id),
                len(projection),
            )
            indexes.append(local)
        return indexes

    @staticmethod
    def _script_slice_name(
        script_events: Sequence[ScriptEvent],
        marker_index: int,
    ) -> str:
        if marker_index >= len(script_events):
            return "script end"
        for content in script_events[marker_index:]:
            if isinstance(content, DialogueLine) and content.handling == "normal":
                return content.spoken_text[:30]
            if isinstance(content, ScriptGap):
                return content.label[:30] or "script gap"
            if isinstance(content, DialogueAudio):
                return repr(content.audio_plan)
        return "ignored script"

    async def _parse_script_events(self) -> list[ScriptEvent]:
        from .document import GroupNode, IgnoreNode, LineNode, RecordingNode, ScriptGapNode, TextNode
        from .forced_alignment import ScriptSlice

        contents: list[ScriptEvent] = []
        pending_text: list[str] = []
        pending_text_node: TextNode | None = None

        def flush_pending_text() -> None:
            nonlocal pending_text_node
            if not pending_text:
                return
            contents.extend(
                self._parse_dialogue_text(
                    "".join(pending_text),
                    error_node=pending_text_node,
                )
            )
            pending_text.clear()
            pending_text_node = None

        for child in self.node.children:
            if isinstance(child, TextNode):
                if pending_text_node is None:
                    pending_text_node = child
                pending_text.append(child.text)
                continue
            flush_pending_text()
            if isinstance(child, RecordingNode):
                continue
            if isinstance(child, IgnoreNode):
                contents.extend(
                    self._parse_dialogue_text(
                        child.text_content,
                        handling="ignore",
                        error_node=child,
                    )
                )
                continue
            if isinstance(child, GroupNode):
                contents.extend(
                    self._parse_dialogue_text(
                        child.text_content,
                        handling="special",
                        node=child,
                        error_node=child,
                    )
                )
                continue
            if isinstance(child, LineNode):
                line_attrs = ScriptSlice.attrs_from_node(child)
                speaker, source_key = self._resolve_speaker_selector(
                    child.speaker, error_node=child
                )
                handling: Literal["normal", "special"] = (
                    "special" if line_attrs or speaker.effect_expression is not None else "normal"
                )
                contents.append(
                    DialogueLine(
                        speaker=speaker,
                        spoken_text=child.normalized_text_content,
                        handling=handling,
                        source=source_key,
                        node=child if handling == "special" else None,
                    )
                )
                continue
            if isinstance(child, ScriptGapNode):
                contents.append(
                    ScriptGap(label=child.label, include_audio=child.mode == "include")
                )
                continue
            contents.append(DialogueAudio(audio_plan=await child.plan(self.ainjector)))
        flush_pending_text()
        return self._insert_transition_gaps(contents)

    @staticmethod
    def _insert_transition_gaps(contents: list[ScriptEvent]) -> list[ScriptEvent]:
        """Insert non-resetting gaps where the dialogue source changes.

        An implicit gap bounds the outgoing source's slice at the preceding
        line's aligned end. It is omitted where an authored gap already ends
        the run, and it never carries the alignment resynchronization that
        explicit gaps request.
        """
        events: list[ScriptEvent] = []
        previous_line: DialogueLine | None = None
        for event in contents:
            if (
                isinstance(event, DialogueLine)
                and previous_line is not None
                and previous_line.source != event.source
                and not (events and isinstance(events[-1], ScriptGap))
            ):
                events.append(ScriptGap(reset_alignment=False))
            events.append(event)
            if isinstance(event, DialogueLine):
                previous_line = event
        return events

    def _parse_dialogue_text(
        self,
        text: str,
        *,
        handling: Literal["normal", "ignore", "special"] = "normal",
        node: DocumentNode | None = None,
        error_node: DocumentNode | None = None,
    ) -> list[DialogueLine]:
        """Parse dialogue text into speaker-scoped lines.

        A new ``DialogueLine`` starts only when the parser encounters a
        non-empty line of the form ``speaker: ...`` and that speaker resolves
        in the current ``SpeakerMapPlan``. Blank lines end only the current
        paragraph, not the current ``DialogueLine``; continuation lines are
        folded into the current speaker's text. The current ``DialogueLine``
        is therefore finalized only by a new recognized speaker stanza or by
        reaching the end of this text chunk.
        """

        text = re.sub(r"^\s*\n", "", text)
        text = re.sub(r"\n\s*$", "", text)
        if not text:
            return []

        lines: list[DialogueLine] = []
        current_speaker: SpeakerVoiceReference | None = None
        current_source: str = "tts"
        current_paragraph: list[str] = []
        current_paragraphs: list[str] = []

        def flush_paragraph() -> None:
            if current_paragraph:
                current_paragraphs.append(" ".join(current_paragraph).strip())
                current_paragraph.clear()

        def flush_stanza() -> None:
            flush_paragraph()
            if current_speaker is None:
                return
            spoken_text = " ".join(paragraph for paragraph in current_paragraphs if paragraph).strip()
            current_paragraphs.clear()
            if spoken_text:
                lines.append(
                    DialogueLine(
                        speaker=current_speaker,
                        spoken_text=spoken_text,
                        handling=(
                            "special"
                            if current_speaker.effect_expression is not None
                            else handling
                        ),
                        source=current_source,
                        node=node,
                    )
                )

        for raw_line in text.splitlines():
            stripped_line = raw_line.strip()
            if not stripped_line:
                flush_paragraph()
                continue
            match = _SPEAKER_LINE_RE.match(stripped_line)
            if match is not None:
                candidate_selector = match.group(1).strip()
                if "~" in candidate_selector:
                    speaker_ref, source_key = self._resolve_speaker_selector(
                        candidate_selector, error_node=error_node or node
                    )
                    flush_stanza()
                    current_speaker = speaker_ref
                    current_source = source_key
                    current_paragraph.append(match.group(2).strip())
                    continue
                try:
                    speaker_ref = self.speaker_map_plan.lookup(candidate_selector)
                except KeyError:
                    speaker_ref = None
                if speaker_ref is not None:
                    flush_stanza()
                    current_speaker = speaker_ref
                    current_source = "tts"
                    current_paragraph.append(match.group(2).strip())
                    continue
            if current_speaker is None:
                raise self.document_error(
                    "Scripts may begin only with a recognized `speaker:` stanza",
                    node=error_node or node,
                )
            current_paragraph.append(stripped_line)

        flush_stanza()
        return lines

    def needs_source_slicing(self) -> bool:
        return any(
            isinstance(content, DialogueAudio)
            or isinstance(content, ScriptGap)
            or (
                isinstance(content, DialogueLine)
                and (
                    content.handling != "normal"
                    or content.source != "tts"
                    or content.speaker.effect_expression is not None
                )
            )
            for content in self.script_events
        )

    def next_non_audio_index(self, start_index: int) -> int:
        index = start_index
        while index < len(self.script_events) and isinstance(self.script_events[index], DialogueAudio):
            index += 1
        return index

    def advance_normal_dialogue_slice_end(self, start_index: int, source: str) -> int:
        index = start_index
        while index < len(self.script_events):
            content = self.script_events[index]
            if isinstance(content, DialogueAudio):
                break
            if isinstance(content, ScriptGap):
                # A gap is an authored end boundary for the preceding run;
                # the following line starts a new aligned run after resync.
                break
            if (
                not isinstance(content, DialogueLine)
                or content.handling != "normal"
                or content.source != source
            ):
                break
            index += 1
        return index

    def slice_end_marker_index(self, end_index: int, source: str) -> int:
        """Return the authored boundary used to end a normal dialogue slice."""
        if source == "tts" or end_index >= len(self.script_events):
            return end_index
        content = self.script_events[end_index]
        if not isinstance(content, ScriptGap) or not content.include_audio:
            return end_index
        for index in range(end_index + 1, len(self.script_events)):
            following = self.script_events[index]
            if isinstance(following, DialogueLine) and following.source == source:
                return index
        return len(self.script_events)

    def _source_has_output(self, source: str) -> bool:
        return any(
            isinstance(event, DialogueLine)
            and event.source == source
            and event.handling != "ignore"
            for event in self.script_events
        )

    def projection_for_source(self, source_key: str) -> list[ScriptEvent]:
        """Retain the events of one recording source's local projection.

        Explicit gaps belong to a source when that source has a line on
        either side, keeping their authored include/exclude policy. Implicit
        transition gaps belong only to the outgoing source; because that
        source necessarily has a preceding line, they never lead a
        projection, so first-use lead-in is preserved. Inline audio follows
        the preceding source.
        """
        retained: list[ScriptEvent] = []
        previous_source: str | None = None
        for index, event in enumerate(self.script_events):
            if isinstance(event, DialogueLine):
                previous_source = event.source
                if event.source == source_key:
                    retained.append(event)
            elif isinstance(event, ScriptGap):
                next_source = next(
                    (
                        following.source
                        for following in self.script_events[index + 1 :]
                        if isinstance(following, DialogueLine)
                    ),
                    None,
                )
                if event.reset_alignment:
                    if previous_source == source_key or next_source == source_key:
                        retained.append(event)
                elif previous_source == source_key:
                    retained.append(event)
            elif isinstance(event, DialogueAudio) and previous_source == source_key:
                retained.append(event)
        return retained

    def _ordered_unique_speakers(
        self,
        dialogue_lines: Sequence[DialogueLine],
    ) -> list[SpeakerVoiceReference]:
        seen: set[str] = set()
        ordered: list[SpeakerVoiceReference] = []
        for line in dialogue_lines:
            key = line.speaker.authored_name.lower()
            if key not in seen:
                seen.add(key)
                ordered.append(line.speaker)
        return ordered

    @staticmethod
    def _preferred_first_words(
        dialogue_lines: Sequence[DialogueLine],
    ) -> str:
        preferred_line = next(
            (
                line
                for line in dialogue_lines
                if line.handling == "normal" and line.spoken_text.strip()
            ),
            None,
        )
        if preferred_line is None:
            preferred_line = next(
                (line for line in dialogue_lines if line.spoken_text.strip()),
                None,
            )
        if preferred_line is None:
            return "empty-script"
        label = " ".join(preferred_line.spoken_text.split()).strip()
        return label[:40] or "empty-script"


__all__ = [
    "DialogueContent",
    "DialogueAudio",
    "DialogueLine",
    "ScriptEvent",
    "ScriptGap",
    "ScriptPlan",
    "ScriptRenderRequest",
    "RegisteredTtsRequest",
    "SpeakerMapPlan",
    "SpeakerVoiceReference",
    "TtsResource",
]
