from __future__ import annotations

import io
import textwrap
import xml.sax
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import yaml
from carthage.dependency_injection import Injector

from .errors import DocumentError, SourceLocation


@dataclass(slots=True)
class DocumentNode:
    """Semantic node produced from the XML input document.

    Document nodes are plain objects rather than injectables. They preserve
    enough source context to produce user-facing document errors and to plan
    into injectable planning objects later.
    """

    location: SourceLocation
    end_location: SourceLocation | None = None
    parent: "ElementNode | None" = None
    attributes: dict[str, str] = field(default_factory=dict)

    @property
    def display_name(self) -> str:
        return self.__class__.__name__

    def error(
        self,
        message: str,
        *,
        location: SourceLocation | None = None,
    ) -> DocumentError:
        return DocumentError(message, node=self, location=location)

    def boolean_attribute(self, attribute_name: str, *, default: bool = False) -> bool:
        raw_value = self.attributes.get(attribute_name)
        if raw_value is None:
            return default
        normalized = raw_value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        raise self.error(
            f"{self.display_name} {attribute_name} must be a boolean "
            "('true'/'false', 'yes'/'no', 'on'/'off', or '1'/'0')"
        )


@dataclass(slots=True)
class TextNode(DocumentNode):
    """Literal text content inside an XML element."""

    text: str = ""

    @property
    def display_name(self) -> str:
        return "text"


@dataclass(slots=True)
class ElementNode(DocumentNode):
    """Base class for semantic XML elements with ordered child nodes."""

    tag_name: ClassVar[str] = ""
    allowed_child_tags: ClassVar[dict[str, type["ElementNode"]]] = {}
    permitted_in_contexts: ClassVar[tuple["ElementContext", ...]] = ()
    accepts_contexts: ClassVar[tuple["ElementContext", ...]] = ()
    allow_text: ClassVar[bool] = False

    children: list[DocumentNode] = field(default_factory=list)

    def __init_subclass__(cls, **kwargs) -> None:
        cls.allowed_child_tags = dict(getattr(cls, "allowed_child_tags", {}))
        cls.permitted_in_contexts = tuple(getattr(cls, "permitted_in_contexts", ()))
        cls.accepts_contexts = tuple(getattr(cls, "accepts_contexts", ()))

        for context in cls.permitted_in_contexts:
            _register_context_class(context.is_this_context, cls)
        for context in cls.permitted_in_contexts:
            for accepting_cls in tuple(context.accepts_this_context):
                _register_allowed_child(accepting_cls, cls)

        for context in cls.accepts_contexts:
            _register_context_class(context.accepts_this_context, cls)
        for context in cls.accepts_contexts:
            for child_cls in tuple(context.is_this_context):
                _register_allowed_child(cls, child_cls)

    @property
    def display_name(self) -> str:
        return f"<{self.tag_name}>"

    def add_child(self, child: DocumentNode) -> None:
        child.parent = self
        self.children.append(child)

    def create_child_element(
        self,
        tag_name: str,
        location: SourceLocation,
        attributes: dict[str, str] | None = None,
    ) -> "ElementNode":
        """Construct a permitted child element or raise a document error."""
        child_type = self.allowed_child_tags.get(tag_name)
        if child_type is None:
            raise DocumentError(
                f"{self.display_name} does not allow child element <{tag_name}>",
                node=self,
                location=location,
            )
        return child_type(
            location=location,
            attributes=dict(attributes or {}),
        )

    def child_elements_named(self, tag_name: str) -> list["ElementNode"]:
        return [child for child in self.element_children if child.tag_name == tag_name]

    def require_one_child(self, tag_name: str) -> "ElementNode":
        children = self.child_elements_named(tag_name)
        if not children:
            raise self.error(f"{self.display_name} requires one <{tag_name}> element")
        if len(children) > 1:
            raise children[1].error(
                f"{self.display_name} may contain only one <{tag_name}> element"
            )
        return children[0]

    def require_children(self, tag_name: str) -> list["ElementNode"]:
        children = self.child_elements_named(tag_name)
        if not children:
            raise self.error(
                f"{self.display_name} requires at least one <{tag_name}> element"
            )
        return children

    @property
    def element_children(self) -> list["ElementNode"]:
        return [child for child in self.children if isinstance(child, ElementNode)]

    @property
    def text_content(self) -> str:
        return "".join(
            child.text for child in self.children if isinstance(child, TextNode)
        )

    @property
    def normalized_text_content(self) -> str:
        return textwrap.dedent(self.text_content).strip()

    def validate_document(self) -> None:
        for child in self.element_children:
            child.validate_document()


@dataclass(slots=True)
class AttributeOrTextValueNode(ElementNode):
    """Element whose semantic value may be authored as text or one attribute."""

    value_attribute_name: ClassVar[str] = "value"

    @property
    def value_from_attribute_or_text(self) -> str:
        attribute_value = self.attributes.get(self.value_attribute_name)
        normalized_attribute_value = (
            attribute_value.strip() if attribute_value is not None else ""
        )
        normalized_text_value = self.normalized_text_content

        if attribute_value is not None and not normalized_attribute_value:
            raise self.error(
                f"{self.display_name} {self.value_attribute_name} attribute cannot be empty"
            )
        if (
            attribute_value is not None
            and normalized_text_value
            and normalized_text_value != normalized_attribute_value
        ):
            raise self.error(
                f"{self.display_name} text content must match the "
                f"{self.value_attribute_name} attribute when both are present"
            )
        if normalized_attribute_value:
            return normalized_attribute_value
        if normalized_text_value:
            return normalized_text_value
        raise self.error(
            f"{self.display_name} requires either a {self.value_attribute_name} "
            "attribute or text content"
        )

    def validate_document(self) -> None:
        self.value_from_attribute_or_text
        return ElementNode.validate_document(self)


@dataclass(slots=True)
class ElementContext:
    """Registry describing which element classes accept or inhabit a context."""

    accepts_this_context: list[type[ElementNode]] = field(default_factory=list)
    is_this_context: list[type[ElementNode]] = field(default_factory=list)


def _register_allowed_child(
    parent_cls: type[ElementNode],
    child_cls: type[ElementNode],
) -> None:
    if not child_cls.tag_name:
        return
    parent_cls.allowed_child_tags[child_cls.tag_name] = child_cls


def _register_context_class(
    classes: list[type[ElementNode]],
    cls: type[ElementNode],
) -> None:
    for index, existing in enumerate(classes):
        if existing is cls:
            return
        if _same_declared_class(existing, cls):
            classes[index] = cls
            return
    classes.append(cls)


def _same_declared_class(left: type[ElementNode], right: type[ElementNode]) -> bool:
    return (
        left.__module__ == right.__module__ and left.__qualname__ == right.__qualname__
    )


AudioPlanContext = ElementContext()


@dataclass(slots=True)
class SpeakerMapNode(ElementNode):
    """Document node for the YAML speaker-to-voice mapping."""

    tag_name: ClassVar[str] = "speaker-map"
    allow_text: ClassVar[bool] = True

    async def plan(self, ainjector):
        from .dialogue import SpeakerMapPlan

        return await ainjector(SpeakerMapPlan, node=self)


@dataclass(slots=True)
class PresetMapNode(ElementNode):
    """Document node for production-scoped effect-chain expressions."""

    tag_name: ClassVar[str] = "preset-map"
    allow_text: ClassVar[bool] = True

    async def plan(self, ainjector):
        from .effects import PresetMapPlan

        return await ainjector(PresetMapPlan, node=self)


@dataclass(slots=True)
class FrontmatterNode(ElementNode):
    """Document node containing optional production metadata as YAML."""

    tag_name: ClassVar[str] = "frontmatter"
    allow_text: ClassVar[bool] = True

    @property
    def frontmatter(self):
        from .frontmatter import parse_frontmatter

        try:
            base_directory = None
            if self.location.source is not None:
                base_directory = Path(self.location.source).parent
            return parse_frontmatter(
                self.normalized_text_content,
                base_directory=base_directory,
            )
        except (TypeError, ValueError, yaml.YAMLError) as exc:
            raise self.error(f"Invalid <frontmatter> YAML: {exc}") from exc

    async def plan(self, ainjector):
        return None


@dataclass(slots=True)
class ScriptNode(ElementNode):
    """Document node for one ordered renderable script unit."""

    tag_name: ClassVar[str] = "script"
    allow_text: ClassVar[bool] = True
    permitted_in_contexts: ClassVar[tuple[ElementContext, ...]] = (AudioPlanContext,)
    accepts_contexts: ClassVar[tuple[ElementContext, ...]] = (AudioPlanContext,)

    @property
    def preset(self) -> str | None:
        preset_name = self.attributes.get("preset")
        if preset_name is None:
            return None
        normalized = preset_name.strip()
        return normalized or None

    @property
    def tts(self) -> str:
        tts_name = self.attributes.get("tts")
        if tts_name is None:
            ancestor = self.parent
            while ancestor is not None and not isinstance(ancestor, ProductionNode):
                ancestor = ancestor.parent
            tts_name = ancestor.tts if ancestor is not None else "vibevoice"
        normalized = tts_name.partition(":")[0].strip().lower()
        if not normalized:
            raise self.error("<script> tts attribute cannot be empty")
        return normalized

    @property
    def tts_parameters(self) -> dict[str, str | bool]:
        """Parse engine-owned whitespace tokens without shell quoting."""
        _, separator, options = self.attributes.get("tts", "").partition(":")
        parameters: dict[str, str | bool] = {}
        if separator:
            for token in options.split():
                key, equals, value = token.partition("=")
                if not key:
                    raise self.error("TTS parameter names cannot be empty")
                parameters[key] = value if equals else True
        return parameters

    async def plan(self, ainjector):
        from .dialogue import ScriptPlan

        return await ScriptPlan.from_node(ainjector, self)

    @property
    def recordings(self) -> list["RecordingNode"]:
        return [
            child for child in self.element_children if isinstance(child, RecordingNode)
        ]

    @property
    def recording_by_source(self) -> dict[str, "RecordingNode"]:
        return {recording.source: recording for recording in self.recordings if recording.source}

    @property
    def recording_by_speaker(self) -> dict[str, "RecordingNode"]:
        return {
            recording.speaker.lower(): recording
            for recording in self.recordings
            if recording.speaker
        }

    def validate_document(self) -> None:
        children = self.element_children
        recordings = self.recordings
        first_other = next(
            (
                index
                for index, child in enumerate(children)
                if not isinstance(child, RecordingNode)
            ),
            None,
        )
        for recording in recordings:
            if first_other is not None and children.index(recording) > first_other:
                raise recording.error(
                    "<recording> must precede other element children of <script>"
                )
        seen_sources: set[str] = set()
        seen_speakers: set[str] = set()
        for recording in recordings:
            if recording.source:
                if recording.source in seen_sources:
                    raise recording.error(
                        f"<recording> source {recording.source!r} is declared more than once"
                    )
                seen_sources.add(recording.source)
            if recording.speaker:
                speaker_key = recording.speaker.lower()
                if speaker_key in seen_speakers:
                    raise recording.error(
                        f"<recording> speaker alias {recording.speaker!r} is declared more than once"
                    )
                seen_speakers.add(speaker_key)
        return ElementNode.validate_document(self)


@dataclass(slots=True)
class RecordingNode(AttributeOrTextValueNode):
    """Script declaration of one recorded dialogue source.

    A recording is named by a single-letter source (``source="a"``) and/or a
    speaker alias (``speaker="sam"``). Dialogue lines reference it through
    the speaker selector ``a~Sam`` or ``~Sam``.
    """

    tag_name: ClassVar[str] = "recording"
    allow_text: ClassVar[bool] = True
    value_attribute_name: ClassVar[str] = "ref"

    @property
    def ref(self) -> str:
        return self.value_from_attribute_or_text

    @property
    def source(self) -> str:
        raw_source = self.attributes.get("source", "")
        normalized = raw_source.strip().lower()
        if not normalized:
            return ""
        if len(normalized) != 1 or normalized in {"~", ":"}:
            raise self.error("<recording> source must be a single letter")
        return normalized

    @property
    def speaker(self) -> str:
        raw_speaker = self.attributes.get("speaker", "")
        return raw_speaker.strip()

    @property
    def key(self) -> str:
        """Stable source key shared by every line that selects this recording."""
        return self.source or f"~{self.speaker}"

    def validate_document(self) -> None:
        self.source
        if not self.source and not self.speaker:
            raise self.error(
                "<recording> requires a source or speaker attribute"
            )
        return AttributeOrTextValueNode.validate_document(self)


@dataclass(slots=True)
class ScriptGapNode(ElementNode):
    """Document node for an explicit omitted region inside a sound-backed script."""

    tag_name: ClassVar[str] = "script-gap"
    allow_text: ClassVar[bool] = False

    @property
    def label(self) -> str:
        raw_label = self.attributes.get("label", "")
        return raw_label.strip()

    @property
    def mode(self) -> str:
        raw_mode = self.attributes.get("mode", "exclude")
        normalized = raw_mode.strip().lower()
        if normalized not in {"exclude", "include"}:
            raise self.error("<script-gap> mode must be either 'exclude' or 'include'")
        return normalized

    def validate_document(self) -> None:
        self.mode
        return ElementNode.validate_document(self)


@dataclass(slots=True)
class IgnoreNode(ElementNode):
    """Document node for dialogue guidance that is rendered and discarded."""

    tag_name: ClassVar[str] = "ignore"
    allow_text: ClassVar[bool] = True


@dataclass(slots=True)
class GroupNode(ElementNode):
    """Document node for a script-local dialogue group with shared audio attrs."""

    tag_name: ClassVar[str] = "group"
    allow_text: ClassVar[bool] = True


@dataclass(slots=True)
class LineNode(ElementNode):
    """Document node for one explicit dialogue line inside a script.

    The speaker attribute doubles as the source selector: a plain name
    selects TTS, ``~Sam`` the recording declared with ``speaker="Sam"``,
    and ``a~Sam`` the recording declared with ``source="a"``.
    """

    tag_name: ClassVar[str] = "line"
    allow_text: ClassVar[bool] = True

    @property
    def speaker(self) -> str:
        raw_speaker = self.attributes.get("speaker")
        if raw_speaker is None:
            raise self.error("<line> requires a speaker attribute")
        normalized = raw_speaker.strip()
        if not normalized:
            raise self.error("<line> speaker attribute cannot be empty")
        return normalized

    def validate_document(self) -> None:
        self.speaker
        if "source" in self.attributes:
            raise self.error(
                "<line> no longer accepts a source attribute; select the "
                "recording through the speaker (for example "
                'speaker="~Anna" or speaker="a~Anna")'
            )
        return ElementNode.validate_document(self)


@dataclass(slots=True)
class MarkNode(AttributeOrTextValueNode):
    """Document node for a zero-length named audio mark."""

    tag_name: ClassVar[str] = "mark"
    allow_text: ClassVar[bool] = True
    value_attribute_name: ClassVar[str] = "id"
    permitted_in_contexts: ClassVar[tuple[ElementContext, ...]] = (AudioPlanContext,)

    @property
    def id(self) -> str:
        return self.value_from_attribute_or_text

    async def plan(self, ainjector):
        from .audio import MarkPlan

        return await ainjector(MarkPlan, node=self, id=self.id)


_register_allowed_child(ScriptNode, IgnoreNode)
_register_allowed_child(ScriptNode, GroupNode)
_register_allowed_child(ScriptNode, LineNode)
_register_allowed_child(ScriptNode, RecordingNode)
_register_allowed_child(ScriptNode, ScriptGapNode)


@dataclass(slots=True)
class ProductionNode(ElementNode):
    """Root document node for one production."""

    tag_name: ClassVar[str] = "production"
    allowed_child_tags: ClassVar[dict[str, type[ElementNode]]] = {
        "speaker-map": SpeakerMapNode,
        "preset-map": PresetMapNode,
        "frontmatter": FrontmatterNode,
    }
    accepts_contexts: ClassVar[tuple[ElementContext, ...]] = (AudioPlanContext,)

    @property
    def tts(self) -> str:
        """Return the default speech backend name for scripts in this production."""

        tts_name = self.attributes.get("tts", "vibevoice")
        normalized = tts_name.strip().lower()
        if not normalized:
            raise self.error("<production> tts attribute cannot be empty")
        return normalized

    def validate_document(self) -> None:
        self.tts
        preset_maps = self.child_elements_named("preset-map")
        if len(preset_maps) > 1:
            raise preset_maps[1].error(
                "A <production> may contain only one <preset-map>"
            )
        frontmatter_nodes = self.child_elements_named("frontmatter")
        if len(frontmatter_nodes) > 1:
            raise frontmatter_nodes[1].error(
                "A <production> may contain only one <frontmatter>"
            )
        if frontmatter_nodes:
            frontmatter_nodes[0].frontmatter
        return ElementNode.validate_document(self)

    @property
    def frontmatter(self):
        from .frontmatter import FrontMatter

        nodes = self.child_elements_named("frontmatter")
        return nodes[0].frontmatter if nodes else FrontMatter()

    @property
    def speaker_map_node(self) -> SpeakerMapNode:
        return self.require_one_child("speaker-map")

    @property
    def script_nodes(self) -> list[ScriptNode]:
        return [
            child for child in self.element_children if isinstance(child, ScriptNode)
        ]

    async def plan(self, ainjector):
        """Plan the production in a child injector with shared production resources."""
        from .audio import AudioPlan
        from .planning import PRODUCTION_PLANNING_INJECTOR_KEY
        from .production import ProductionPlan
        from .sound import ProductionDocumentPath
        from .effects import EffectChainRegistry

        production_injector = Injector(parent_injector=ainjector.injector)
        if (
            production_injector.injector_containing(ProductionDocumentPath) is None
            and self.location.source is not None
        ):
            production_injector.add_provider(
                ProductionDocumentPath(Path(self.location.source))
            )
        production_injector.add_provider(
            PRODUCTION_PLANNING_INJECTOR_KEY, production_injector
        )
        inherited_effect_chains = ainjector.injector.injector_containing(
            EffectChainRegistry
        )
        if inherited_effect_chains is None:
            production_injector.add_provider(EffectChainRegistry())
        else:
            production_injector.add_provider(
                inherited_effect_chains.get_instance(EffectChainRegistry).copy()
            )
        production_ainjector = production_injector(type(ainjector))
        preset_maps = self.child_elements_named("preset-map")
        planned_children = []
        if preset_maps:
            planned_children.append(await preset_maps[0].plan(production_ainjector))
        planned_children.extend(
            [
                await child.plan(production_ainjector)
                for child in self.element_children
                if not isinstance(child, PresetMapNode)
            ]
        )
        audio_plans = [plan for plan in planned_children if isinstance(plan, AudioPlan)]
        production_plan = await production_ainjector(
            ProductionPlan,
            node=self,
            audio_plans=audio_plans,
            attrs=None,
        )
        return production_plan


class _ProductionContentHandler(xml.sax.handler.ContentHandler):
    """SAX handler that builds the semantic document tree with source locations."""

    def __init__(self, source_name: str | None) -> None:
        super().__init__()
        self.source_name = source_name
        self.locator = None
        self.stack: list[ElementNode] = []
        self.root: ProductionNode | None = None

    def setDocumentLocator(self, locator) -> None:  # noqa: N802
        self.locator = locator

    def startElement(self, name: str, attrs) -> None:  # noqa: N802
        location = self._current_location()
        attributes = {str(key): str(value) for key, value in attrs.items()}
        if not self.stack:
            if name != "production":
                raise DocumentError(
                    "The document root must be <production>",
                    location=location,
                )
            root = ProductionNode(location=location, attributes=attributes)
            self.root = root
            self.stack.append(root)
            return

        parent = self.stack[-1]
        child = parent.create_child_element(name, location, attributes)
        parent.add_child(child)
        self.stack.append(child)

    def endElement(self, name: str) -> None:  # noqa: N802
        node = self.stack.pop()
        node.end_location = self._current_location()
        if node.tag_name != name:
            raise DocumentError(
                f"Malformed XML close tag </{name}> for {node.display_name}",
                node=node,
            )

    def characters(self, content: str) -> None:
        if not content or not self.stack:
            return
        parent = self.stack[-1]
        if not parent.allow_text and not content.isspace():
            raise DocumentError(
                f"{parent.display_name} does not allow text content",
                node=parent,
                location=self._current_location(),
            )
        if parent.allow_text:
            parent.add_child(TextNode(location=self._current_location(), text=content))

    def _current_location(self) -> SourceLocation:
        if self.locator is None:
            return SourceLocation(self.source_name, None, None)
        line = self.locator.getLineNumber()
        column = self.locator.getColumnNumber()
        return SourceLocation(
            self.source_name,
            line if line >= 0 else None,
            column + 1 if column >= 0 else None,
        )


from . import sound as _sound  # noqa: F401


def parse_production_string(
    xml_text: str, *, source_name: str | None = None
) -> ProductionNode:
    """Parse XML text into a validated ``ProductionNode`` tree."""
    handler = _ProductionContentHandler(source_name=source_name)
    try:
        xml.sax.parse(io.StringIO(xml_text), handler)
    except xml.sax.SAXParseException as exc:
        raise DocumentError(
            exc.getMessage(),
            location=SourceLocation(
                source_name,
                exc.getLineNumber(),
                exc.getColumnNumber() + 1,
            ),
        ) from None
    if handler.root is None:
        raise DocumentError("The XML document did not produce a <production> root")
    handler.root.validate_document()
    return handler.root


def parse_production_file(path: str | Path) -> ProductionNode:
    """Read and parse a production XML file."""
    xml_path = Path(path)
    with xml_path.open("r", encoding="utf-8") as handle:
        return parse_production_string(handle.read(), source_name=str(xml_path))
