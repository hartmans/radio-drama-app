# Goal

Create an app that turns a human-edited XML production document into a radio drama, while keeping the core interfaces reusable as additional models, scene structure, effects, and alignment features are added.

# Architectural assumptions

* Python
* async orchestration with thread or process offload where model APIs or performance require it
* numpy arrays as the in-process audio representation
* Carthage dependency injection for shared resources and non-local state
* model-facing resources should stay narrow enough that they can eventually move into separate processes or interpreters
* document-facing APIs should prefer strong user-facing errors for invalid input, while programmer misuse can continue to surface as ordinary Python exceptions
* `radio_drama.text.normalize_text_punctuation` is the shared opt-in boundary utility for converting typographic single and double quotes, en and em dashes, and ellipses to stable ASCII forms; authored dialogue remains Unicode unless a consumer applies it

## Effect Function Documentation

Effect chain functions are documented in `docs/effects.md`. When modifying any effect function (parameters, behavior, output), the corresponding documentation must be updated to reflect those changes. The effects documentation provides audio characteristics, configuration guidelines, and examples for each effect.

# Current architecture

## Interactive REPL

`radio_drama.repl` is a consumer of the library's public document, planning,
rendering, effects, and injection interfaces; REPL needs should not introduce
special behavior into those interfaces. See
[`docs/repl.md`](docs/repl.md) for the user-facing expression interface and
[`radio_drama/repl/internals.md`](radio_drama/repl/internals.md) for REPL design
and implementation notes.

## Document layer

The XML document is parsed into a semantic tree of `DocumentNode` objects. These nodes are plain objects, not injectables.

Current document contract:

* the root is `<production>`
* document nodes retain XML attributes in `DocumentNode.attributes`
* concrete element classes declare a class-level `tag_name`
* child placement is driven by class-level contexts rather than by per-instance child-tag dictionaries
* `<production>` may contain zero or one `<speaker-map>`, zero or one `<preset-map>`, zero or one YAML `<frontmatter>`, plus any element permitted in the audio-plan context
* `<speaker-map>` content is YAML mapping speaker names to voice references
* `<preset-map>` content is an ordered YAML mapping from preset identifiers to restricted effect-chain expressions
* `<script>` content is speaker-authored dialogue text
* a `<script>` may declare one or more leading `<recording>` elements, each named by a single-letter `source` name, a `speaker` alias, or both (at least one is required); each reuses the sound-reference and audio-attribute contract of `<sound>`
* a speaker selector chooses the dialogue source: plain `Speaker` selects TTS, `~Speaker` selects the recording declared with `speaker="Speaker"`, and `a~Speaker` selects the recording declared with `source="a"` regardless of the speaker name. Stanza headers (`a~Speaker: text`) and `<line speaker="...">` use the same selector, and `<line>` no longer accepts a `source` attribute
* `<line speaker="...">...</line>` may appear inside a script to author one explicit dialogue line without reparsing its text content as `speaker: ...`
* `<group ...>...</group>` may appear inside a script to parse its text as ordinary dialogue stanzas while assigning one shared script-slice node and one shared set of audio attrs to the resulting dialogue lines
* any audio-producing element may set audio attributes such as `pre_gap`, `post_gap`, `length`, `gain`, `effect`, `pan`, `preset`, `first_mark`, `last_mark`, and looping attrs such as `loop_beg`, `loop_end`, `loop_loops`, `loop_until`, `loop_silence`, `loop_outro`, and `loop_whole`
* `<script>` accepts any element permitted in the audio-plan context, including nested `<script>` and `<sound>`
* `<sound>` identifies a named sound either as `<sound ref="door" />` or `<sound>door</sound>`
  `from` and `to` are sound-specific trim attributes in source-file time, not general outer audio attrs
* `<mark>` identifies a named zero-duration cut point either as `<mark id="chapter2" />` or `<mark>chapter2</mark>`
* relative `<sound>` references are resolved under a configured sounds directory when one is supplied, otherwise under a `sounds/` tree next to the source XML document
* a script may contain stanza continuation lines and paragraph breaks
* an empty script is valid

The document layer is responsible for:

* preserving source locations for user-facing errors
* enforcing document structure
* exposing semantic nodes that know how to plan themselves into planning objects
* normalizing document-authored sound references even before sound planning exists
* normalizing element values that may be authored either in text content or in one distinguished attribute
* maintaining the context registry that turns “this node is permitted in audio-plan contexts” and “this node accepts audio-plan contexts” into `allowed_child_tags`

The document layer is not responsible for model loading, batching, or resource ownership.

## Planning layer

Planning turns semantic document nodes into injectable `PlanningNode` objects.

Current planning contract:

* every semantic node that participates in production planning exposes `plan(ainjector)`
* all concrete plans are `AsyncInjectable`
* every plan has a `render()` path, even if rendering is a no-op
* plans retain the source document node that produced them
* `render()` is memoized per plan instance so duplicate callers share work
* every plan may expose `child_plans()` for traversal, and `all_plans()` walks the reachable plan graph once by identity so shared subplans such as one `AlignedScriptSource` are not revisited through multiple `ScriptSlice`s
* `radio_drama.planning` now holds the shared planning substrate:
  * `PlanningNode`
  * typed audio-attribute aliases such as `AudioAttrs`
  * the production-planning injector key used to publish production-scoped plans while planning is still in progress
* `radio_drama.audio` now holds reusable audio-plan primitives and audio-format helpers
* `radio_drama.dialogue` now holds speaker-map resolution, normalized dialogue data types, and script planning
* `radio_drama.production` now holds the top-level production compose plan
* `AudioPlan` is the central base type for plans whose `render()` returns `RenderResult`
* `AudioPlan` also owns layout state and exposes a memoized `layout()` pass before render-time mixing or DSP
* each `AudioPlan.render_node()` result must own the mutable audio buffer passed to `post_render()`; gain, authored effects, pan, and render geometry may mutate that buffer in place without changing a shared source or another rendered occurrence
* document-authored audio attributes are currently `start`, `end`, `pre_gap`, `post_gap`, `length`, `gain`, `effect`, `pan`, `preset`, `first_mark`, `last_mark`, `loop_beg`, `loop_end`, `loop_loops`, `loop_until`, `loop_silence`, `loop_outro`, and `loop_whole`
* any element that plans into an `AudioPlan` may author those audio attributes
* `AudioPlan.attrs_from_node(node)` is a class method that parses one node's audio attributes into typed values, stores them in `self.attrs`, and `process_attrs()` then applies those typed attrs to the instance
* `process_attrs()` is responsible for cross-attribute validation such as rejecting `start` with `pre_gap`, and rejecting `length` with `post_gap`
* `pan` is validated as an expression at planning time but evaluated only at render time, because it may depend on render-time audio mark positions
* `preset` is parsed into `AudioPlan.preset_key` metadata and is consumed by the nearest enclosing `ComposeAudioPlan` when that compose builds preset buses during render
* looping is handled through `AudioPlan.async_resolve()`, which may replace one plan with a wrapping `LoopPlan`
* every document node's audio attributes must be consumed by the outermost `AudioPlan` produced from that node; inner plans produced from the same node therefore receive `attrs={}`
* every `AudioPlan.layout()` computes intrinsic layout facts for that node:
  * `inner_first`
  * `inner_last`
  * `advance`
  * `natural_length`
  * `mark_positions`
* container plans, especially `ComposeAudioPlan`, additionally compute child placement in outer geometry:
  * `start`
  * `end`
  * `length`
* every `AudioPlan` may receive parent-scope incoming marks after placement and before render; those inherited marks are available to render-time automation and, for plans such as `LoopPlan`, may also influence layout-time expression evaluation
* explicit `start` is special: it establishes the mapping from parent outer time into the child's inner geometry, so it only sees outer-scope values and may not depend on child-local `natural_length` or `inner_*` names
* each production planning injector owns one `EffectChainRegistry`, copied from the built-ins so document overrides cannot leak between productions
* a `<preset-map>` is planned before every audio-producing child regardless of its XML position; its YAML entries are evaluated in mapping order so each entry can reference or replace presets established by earlier entries
* all remaining production children are planned in document order; speaker maps participate as ordinary planning nodes and audio-producing children are collected into the top-level `ProductionPlan`

Current plan types:

* `SpeakerMapPlan` in `radio_drama.dialogue`: validates and resolves speaker names to voice references
  once ready, it registers itself in the production injector so later scripts can find it
* `ScriptPlan` in `radio_drama.dialogue`: parses the complete authored timeline, assigns each dialogue line a source key, and registers a TTS request only when at least one output-producing line selects TTS
  `ScriptPlan.script_events` is the ordered authored script timeline
  `DialogueContent` is the subset of `ScriptEvent` entries that participates in synthesis or forced-alignment timing
  `DialogueLine` holds spoken text, a source key (`"tts"` or the key of the selected `<recording>` declaration), and a handling mode such as `normal`, `ignore`, or `special`
  `ScriptGap` is a non-spoken dialogue-content boundary with two independent policies: `reset_alignment`, which tells forced alignment to resynchronize across the omitted region (true for explicit gaps, false for implicit source-transition gaps), and `include_audio`, which extends the preceding slice through the next same-source line's aligned start or the source end when none exists; otherwise the slice ends at the preceding line's aligned end
  `DialogueLine.node` may point back to the originating document node when later planning needs a stable node boundary
  `DialogueAudio` is a non-dialogue `ScriptEvent` that wraps an inner `AudioPlan` such as `SoundPlan`
* `SoundPlan` in `radio_drama.sound`: resolves one sound asset during planning, optionally trims it with `from` / `to` in source-file time, sizes it during layout, and renders one normalized clip
* `MarkPlan` in `radio_drama.audio`: renders zero frames of silence and introduces one named audio mark into plan composition
* `AlignedScriptSource`: a non-`AudioPlan` planning node for one narrow audio provider and one source-local event projection. Its provider may be a registered TTS `ScriptPlan` or a `SoundPlan`; it returns the provider's dry `RenderResult`, aligned local events, and local marker frames.
* `ScriptSlice` in `radio_drama.forced_alignment`: an `AudioPlan` that slices an `AlignedScriptSource` result between two marker indexes
* `SlicePlan` in `radio_drama.audio`: renders a time slice of an already-rendered `RenderResult`
* `ComposeAudioPlan` in `radio_drama.audio`: lays out child `AudioPlan`s concurrently, computes child placement in outer geometry, bubbles and suppresses marks, renders child audio into compose-local preset buses, applies each preset bus once, and then sums the buses into one shared timeline
* `LoopPlan` in `radio_drama.audio`: wraps another `AudioPlan`, evaluates `loop_beg` and `loop_end` in the wrapped plan's inner geometry, evaluates `loop_until` in the loop plan's own inner geometry, may rebase parent-scope incoming marks into that same inner geometry for explicit-start loops, repeats the chosen interval with optional inter-loop silence and optional outro rendering, and suppresses wrapped marks from the repeated region while preserving pre-loop and boundary marks
* `ProductionPlan` in `radio_drama.production`: the top-level `ComposeAudioPlan`, preserving child order across all production-level audio nodes and then applying the special `master` preset to the final trimmed production audio

Current mark/cut contract:

* every `AudioPlan` exposes `mark_names`, the names of unambiguous marks bubbled up from its immediate inner plans plus any local `first_mark` / `last_mark`
* after layout, `mark_positions` maps the marks that remain unambiguous in the plan's output to positions in the plan's local timeline
* `MarkPlan` introduces one explicit authored mark, while any audio-producing node may also introduce boundary marks through `first_mark` and `last_mark`
* `LoopPlan` suppresses bubbled wrapped marks from the repeated region, preserving only the first instance of boundary marks and any surviving pre-loop or outro marks
* loop mark names bubble during planning, before loop layout can determine which repeated marks have positions; a `LoopPlan` may therefore expose a `mark_names` entry for which it later cannot provide a `mark_positions` entry
* container plans bubble marks upward while suppressing any mark that becomes ambiguous among sibling plans
* `cut_before_mark(mark_id)` mutates a plan in place so later rendering begins at that mark when the mark remains unambiguous through the container path
* `cut_after_mark(mark_id)` mutates a plan in place so later rendering stops at that mark under the same ambiguity rules
* cutting at any mark inside a `LoopPlan` is unsupported and raises an error
Planning rule for presets:

* `ScriptNode.plan()` is the public entry point and `ScriptPlan.from_node()` constructs the source graph
* source pruning happens before source planning: an unused recording does not create a `SoundPlan` or alignment request, and a recording-only script does not register a TTS request
* mixed scripts construct one `AlignedScriptSource` per retained source and compose source-routed `ScriptSlice` plans with inline audio in authored order
* marker indexes belong to each source-local projection; the planner routes authored slice boundaries to those local indexes while constructing slices
* `<ignore>` content is part of the dry script request but omitted from the composed output: cross-line backends (VibeVoice, MOSS-TTSD) render it inside the script audio for conditioning, and slicing discards it at its content boundaries; line-oriented backends skip it at synthesis and report a zero-width span at its boundary
* a `<line>` with no audio attrs is just another `normal` `DialogueLine` and merges into adjacent normal dialogue slices
* a `<line>` whose `ScriptSlice.attrs_from_node(line_node)` result is non-empty becomes a `special` `DialogueLine`; aligned planning then emits a dedicated `ScriptSlice` for only that line, using the line node as the slice node so its audio attrs are consumed by that outermost slice
* dialogue text parsed from `<group>` becomes `special` `DialogueLine`s whose `node` is the group node; aligned planning therefore emits one dedicated `ScriptSlice` per resulting grouped line, with the group's audio attrs consumed by each slice
* each recording projection retains that source's `DialogueLine`s, inline `DialogueAudio` while the preceding dialogue source is that recording, explicit `ScriptGap`s when that source has a line on either side, and implicit transition gaps only for the outgoing source. An implicit gap always follows a line of its outgoing source, so it never leads a projection; first-use lead-in from the source beginning is preserved
* native and forced-aligned dialogue timing preserve unknown boundaries as NaN, including in the existing TTS cache span fields. Recording and TTS projections share boundary handling; fallback spans are used only for legacy inline-audio placement. A slice reports an unknown boundary when it needs that boundary for placement
* each dialogue line prefers an exact normalized match to whole original transcription segments, then whole acoustically aligned clauses, then word matching. Matches may span consecutive clauses and advance through the recording in order; unrelated unmatched lines do not disable clause matching. Original segment boundaries remain available even when word alignment is required elsewhere
* alignment matching normalizes spoken zero through nine to digit tokens, splits numeric groups into digits, treats spoken point like a decimal point, and ignores hyphens. Authored speech is unchanged; expanded ASR tokens retain their original word timestamps
* alignment requests for projections containing alignment-resetting gaps require word timings so resynchronization can match transcript words within the source audio; clause-only shortcuts remain available for projections without them. Forced-alignment cache versions invalidate computed timing when the alignment algorithm changes while preserving synthesized audio
* `<script-gap>` creates an explicit `ScriptGap` boundary in the authored timeline (`reset_alignment=True`). It does not contribute transcript text and requests an aligned end/start boundary rather than being inferred from a source transition. `mode="exclude"` is the default (`include_audio=False`) and ends the preceding slice at the preceding line's aligned end; `mode="include"` (`include_audio=True`) retains that interval through the next same-source line's aligned start, or through the end of the source when none exists
* source transitions between dialogue lines of different sources insert an implicit `ScriptGap` into the authored timeline (`reset_alignment=False`, `include_audio=False`) unless an explicit gap already ends the preceding run. The implicit gap bounds the outgoing source's slice at the preceding line's aligned end without asking alignment to resynchronize; a source used again later continues from its own aligned position, and a source that never transitions out continues through the end of that source
* if the same script also has audio attributes, those attrs are attached to the outermost audio plan for that script: either the plain `ScriptPlan`, or the composed aligned plan when alignment is needed
* `preset` stays on that outermost audio plan as metadata rather than introducing another wrapper plan
* when a `ComposeAudioPlan` renders, each child contributes its rendered audio to either the child's own preset bus or, if the child is otherwise dry, the compose node's own preset bus
* a `ComposeAudioPlan` therefore consumes its own preset locally and returns dry audio upward to its parent compose
* sibling children that land on the same preset bus share DSP state across adjacency and across silence within that compose timeline
* higher-level production planning therefore deals in `AudioPlan` rather than bare `ScriptPlan`
* a script resolves its `SpeakerMapPlan` from the production injector at planning time and raises a document error if no speaker map has been planned
* a script selects its speech backend by resolving `InjectionKey(TtsResource, tts=<name>)`; an explicit `<script tts="...">` wins, otherwise the script inherits `<production tts="...">`, whose backward-compatible default is `vibevoice`, while additional names may be supplied by application or TTS configuration
* the top-level production render is mastered through the named `master` preset after production trimming
* `ComposeAudioPlan` lays out automatic-start children first, gathers their parent-scope marks, resolves each explicit child's `start`, and then lays out explicit-start children with those marks available as incoming scope

Recording sources exist primarily to support three authoring patterns, and the transition rules above follow from them:

* the common case is including audio that TTS renders wrong or that is not purely vocal — screams, moans, humming. Dialogue lines serve as anchors and transition points, and some of the surrounding audio may not align well; source transitions therefore cut tightly at line ends by default, and explicit `mode="include"` gaps are the tool for retaining unalignable material through the next anchor. Transitions where the audio provides no usable marker are an unsolved problem and out of scope for the current design
* the application is used as a production editor to clean up a transcript or mix in sounds and effects; in that case all of the audio may be alignable
* a recording is a previous take of TTS output being augmented or adjusted

In the second and third cases — and sometimes the first — the author switches sources because the source audio has reached a point it no longer wants, so tight transition cuts are the right default there as well.

`radio_drama_injector()` is the standard one-time application initialization for radio-drama planning and rendering. It installs shared resources while preserving caller overrides from a parent injector and sizes the supplied event loop's default executor to the logical CPUs available to the process. When callers supply an `output_path`, it also installs the `CacheManager`, which derives the shared speech-cache root from that output path unless the caller overrides `InjectionKey("cache_dir")` directly. Planning a production creates a plain child injector for its production-scoped planning state and effect registry; it inherits application resources rather than repeating application initialization.

Output responsibilities are split deliberately. `radio_drama.frontmatter` owns
the format-neutral metadata value, YAML validation, metadata-to-container
mapping, credits-comment construction, and WAV/FLAC/MP3/Ogg/M4A file encoding.
Production-relative JPEG or PNG artwork is represented by `FrontMatter` and
encoded through each container's native front-cover mechanism.
`radio_drama.freesound` recognizes and resolves external Freesound attribution.
`radio_drama.production.write_production()` coordinates a completed production
plan and render result with those services; CLI and REPL production output use
that same entry point.
`radio_drama.podcast_guid` is a standard-library-only UUID generator for
creating a persistent episode identity. Optional podcast publication writes a
sibling staticsite Markdown page through `radio_drama.frontmatter` from the
already-authoritative `FrontMatter`;
staticsite remains responsible for site and feed generation.

## Resource layer

Resources own model lifecycle, batching, and other shared external state.

Current resource contract:

* `TtsResource` is the backend-independent injectable speech interface; its `register_request()` method accepts a script-level `ScriptRenderRequest` and returns a lazy, cache-mediated registration with asynchronous `render()` and `ensure_timing()` methods
* `VibeVoiceResource`, `QwenTtsResource`, and `ProxyTtsResource` implement `TtsResource`
* concrete injectable classes are registered as factories under qualified `TtsResource` keys, so document TTS names do not require hard-coded dispatch in `ScriptPlan`
* `ScriptRenderRequest` carries ordered `DialogueLine` objects plus a short leading-text label for cache/debug artifacts
* each canonical `SpeakerVoiceReference` is shared by its speaker's dialogue lines and may be enriched in place with derived reference metadata such as an ASR transcript
* `ScriptRenderRequest` is also the shared speech-cache identity: it owns the stable semantic hash and the human-readable first-words label used in filenames
* that script-render cache is intentionally production-facing rather than purely implementation-facing: once the director accepts how a production sounds, the cached `ScriptRenderRequest` artifacts may effectively become part of the accepted production assets, so cache-key stability is allowed to be higher there than in purely derived global caches
* backend registrations return `BackendTtsResult`: model-native audio, its sample rate, and optional model-independent `ScriptTiming`; the shared registration converts cached native audio to the production format before returning `ScriptRenderResult`
* `ScriptTiming` in `rendering.py` contains an ordered `DialogueLineTiming` span for each dialogue line, plus `DialogueMarkTiming(previous_end, next_start)` entries parallel to its `mark_offsets`. Unknown sides are `None`. Native and forced-alignment timing share these types; marker frames remain the downstream slicing interface
* `VibeVoiceResource` derives its Transformers chat-template conversation and voice references internally from those dialogue lines, sharing a slot for the same resolved reference path and gain regardless of authored speaker name or output effects
* VibeVoice uses native Transformers 5.17+ and defaults to `bezzam/VibeVoice-7B-hf`; scripts are batched contextual conversations, and guidance and diffusion-step settings are forwarded to generation. Model classes load lazily without a vendored package or generation-cache compatibility patches.
* `ProductionConfig.upstream_vibevoice` (`--upstream-vibevoice`) selects `UpstreamVibeVoiceResource` for the built-in `vibevoice` speech backend. It shares request queueing, cache identity, reference preprocessing, and output conversion with the native resource, but uses the installed upstream processor's script/voice-sample API and original-format checkpoint. Alignment remains independently selected. Upstream compatibility and segment resets belong to that package; `VIBEVOICE_RESET` only affects the native implementation. Model imports remain lazy, and each process should use one VibeVoice implementation because upstream registers its own Transformers model classes.
* `QwenTtsResource` accepts the same `ScriptRenderRequest` objects and renders scripts by cloning each `DialogueLine` speaker voice line-by-line before concatenating one script result
* all speech backends preprocess incoming reference voice audio through the shared internal voice-preprocess chain before handing it to the model, followed by the speaker reference gain
* requests are registered during planning and may remain pending until some caller renders one of them
* registration validates cached audio and loads available timing before returning; cache misses are queued with the backend immediately, so rendering any registered miss can batch all previously registered misses even when callers render sequentially
* speech generation and forced alignment remain lazy; forced-alignment reuse is checked against the requested projection when timing is needed
* backend output remains in its native format; the cache-mediated registration returns audio in the configured production sample rate and channel layout
* named TTS definitions are loaded from `$XDG_CONFIG_HOME/radio-drama/tts.toml`, falling back to `~/.config/radio-drama/tts.toml`. The production injector selects a backend by exactly one of `image` or `base_url`. Configured names override built-ins and explicit injector providers retain precedence.
* `OpenAITtsResource` uses `base_url` to call the OpenAI speech endpoint directly. A resource may own a server process started on demand. Each script has independent per-speaker direction and reference state. Directed takes replace the reference for subsequent lines, and `()` or `[]` restores the original. Named voices use instructions instead. Line spans follow decoded frame counts, including zero-duration skipped lines.
* an `image` definition names a Podman image and may provide a command, environment, network and IPC modes, a private shared-memory size, and explicit persistent bind mounts. Missing configured host mount directories are created before launch; a shared-memory size is ignored with host IPC because the container uses the host's `/dev/shm`
* `ProxyTtsResource` retains registrations until rendering begins and prepares normalized reference WAVs under `normalized_voices` in the production cache before every submission; aliases sharing a resolved source path and gain share a container path. The production cache root is mounted read-write as `/cache` and used as the container working directory, so newly encountered voices are available to the resident container without additional mounts or a restart
* the proxy normalized-reference cache deliberately depends only on normalized speaker name; changes to a speaker's source voice, gain, or the shared preprocessing chain require clearing the production cache
* `radio_drama_tts_container.SpeakerSlots` lets container engines share model speaker slots by reference path and gain, independently of authored speaker names and output effects; reference audio already includes gain applied by the host
* proxy stdin and stdout carry protocol-versioned JSON objects one per line; stderr remains available for container diagnostics, and the initial container response advertises a set of capabilities; the shared container server redirects incidental third-party stdout during rendering to stderr so model status output cannot corrupt the protocol stream, and writes full engine tracebacks to stderr before returning structured protocol errors
* `needs_transcript` requests host-side transcription of encountered shared speaker references; `streaming` enables single-request audio delivery over Unix sockets in a separately mounted temporary directory. Command responses identify ready sockets and native audio formats; batch command messages remain compatible with existing containers
* proxy render requests serialize semantic dialogue lines and script gaps, replacing host voice paths with prepared reference paths in `/cache` and grouping speaker reference metadata in a nested speaker object
* batch proxy responses return cache-relative WAV paths and optional dialogue-line spans; the host rejects absolute and parent-traversing paths and reads the model-native artifact from the production cache
* the proxy serializes startup, multiplexes command responses by request ID through one reader, and permits one outstanding batch alongside streaming commands. The cache wrapper owns streaming replay, independent streaming alongside an active batch, a persistent completed winner, and non-rendering audio availability checks; its interface contract is documented on `RegisteredTtsRequest` in `dialogue.py`
* the container protocol loop dispatches async engine callbacks while continuing to read commands and serializes batch callbacks. Streaming engines coordinate model access across batch and streaming paths. Engine schedulers own admission limits and supported concurrency; scripts keep independent conditioning state, and context-dependent lines retain their authored order
* each configured proxy backend uses the shared script-render cache contract under its own backend name; cache hits are resolved before container startup or capability-driven reference transcription
* `radio_drama_tts_container` is a Python-standard-library-only helper package for container engines; it supplies the protocol loop, deterministic artifact naming, PCM16 WAV writing, and reusable line-oriented WAV assembly, while each `tts_engines/<name>` directory owns its Containerfile and engine-specific dependencies and code
* container builds use the repository root as their build context so engine images can copy `radio_drama_tts_container` without publishing it separately
* every new TTS engine must honor speaker gain and consume reference audio processed through the shared voice-preprocessing chain; proxy engines satisfy both requirements by consuming the host-prepared mounted reference WAVs
* proxy engines receive all currently pending scripts together and may batch model-native work at either script or line granularity when their inference API permits it; an upstream batch-size-one decoder may instead serialize inference on one resident model while caching reusable speaker features
* line-oriented proxy engines may use `radio_drama_tts_container` helpers to flatten dialogue across pending scripts, concatenate model-native WAV segments, and derive exact line spans while preserving script result boundaries. Those helpers, and Qwen's host-side equivalent, skip ignored guidance lines and empty lines before synthesis and expand the result to zero-width spans at their boundaries, so native timing reports one span per authored line
* `CacheManager` is the production-scoped mapping from cache type names such as `vibevoice` and `qwentts` to `CacheCollection` objects
* `CacheManager` derives the shared cache root from the production `output_path`, while still allowing a direct `InjectionKey("cache_dir")` override for callers that need to place the cache elsewhere
* output encoding is not part of cache identity: the shared helper normalizes `.wav`, `.flac`, `.mp3`, `.ogg`, and `.m4a` outputs to the sibling `<stem>.wav.cache`, and application, backend, and REPL injectors all reach that rule through `CacheManager`
* the REPL may explicitly select a session cache directory; that selection takes precedence over document-derived cache locations and persists across document loads
* `CacheCollection` keeps the existing filename scheme abstractly: each artifact stem is `{collection_name}_{sanitized_first_words}_{semantic_hash}`, so VibeVoice cache filenames stay stable while Qwen uses the same contract with a different collection prefix
* the backend-independent TTS cache persists model-native WAV output plus a flat adjacent `.meta` JSON object containing the sample rate, frame and channel counts, alignment key, and optional dialogue-line spans
* the alignment key combines an alignment-format version, the cached audio file's identity, and the alignment projection; a projection change reruns forced alignment and rewrites only `.meta`, while an unchanged key reuses timing across sessions
* a backend may provide native line spans; otherwise `ensure_timing()` asks the injected `ForcedAlignmentResource` for spans and stores them in the same metadata format. Recorded-source forced alignment remains uncached
* old VibeVoice `{wav,json}` pairs retain their existing stems: the VibeVoice backend can read them once, after which the shared layer adds `.meta` without rewriting the WAV. Other old backend-specific JSON metadata is not part of the new cache contract
* cache lookup may run a validator over the discovered subtype-to-path mapping; validation failures delete the stale files before the miss path repopulates the cache
* `VoiceReferenceTranscriptionResource` uses the selected alignment resource for transcription and owns a backend-identity/preprocessing-versioned global text cache for reference voices; Qwen uses it while constructing prompt features, and proxy resources use it only when requested by container capabilities
* Qwen also keeps a separate global prompt-feature cache for reference voices; unlike the production script-render cache, that prompt cache is implementation-facing and therefore includes the current reference-voice preprocessing version in its cache key
* injector initialization selects `WhisperXResource` or `QwenAlignmentResource` under the unqualified `ForcedAlignmentResource` key using `ProductionConfig.alignment_backend`; consumers and tests inject this interface. Qwen is the default for alignment and reference transcription; WhisperX remains explicitly selectable
* `forced_alignment.base` defines queued requests and neutral `AlignmentResult`, `WordTiming`, `AlignedClause`, and `TranscriptionResult` contracts. Backend payloads stay in adapters. Seconds refer to input audio; word order follows the transcript; missing boundaries remain unknown
* `forced_alignment.projection` matches intact authored lines and refines character offsets from the accepted full-line word correspondence. Internal failures cannot change line bounds or search cursors. Exact original WhisperX clauses retain priority
* recording timing uses a source-local projection containing only `DialogueLine`s whose source is that recording, plus the retained gaps and inline audio described above. TTS timing includes all dialogue lines, including those whose final output comes from the recording. Both paths use `ScriptTiming` and the same boundary-to-marker algorithms over their respective projections. Alignment-resetting script gaps and internal marks require word alignment. Native TTS line bounds remain authoritative when forced alignment enriches marks
* offsets change the derived timing cache key, which also includes backend identity and language, without changing the synthesized audio cache identity
* prepared `ScriptPlan(node=..., script_events=..., tts=...)` supports callers with resolved dialogue lines, retaining document/error context
* Qwen uses native Transformers APIs, independently lazy ASR/alignment models, and configurable batches of overlapping 180-second windows (10-second overlap). Recording windows use text and absolute timestamp correspondence for seams, with bounded bridge retries
* complete Qwen transcripts align without ASR at any duration. Long inputs advance through overlapping bounded windows using stable supplied word identities and validated overlap; ambiguous placement raises explicitly rather than truncating text or falling back to ASR. Unknown word boundaries remain represented. Forced alignment can assign plausible times to incorrect supplied words; projection cannot guarantee their acoustic correctness
* importing the package must not load models or import model backend implementation classes. Resources defer those imports and model loading until inference requires them, so selecting a backend or replaying cached results does not require unrelated model packages
* heavyweight model loads, backend imports, and shared runtime initialization are serialized process-wide; shared lazy dependencies needed by inference are initialized before the first model is released for use, and inference can then run concurrently
* `NormalizedSoundCache` owns production-scoped sound normalization tasks so multiple `SoundPlan`s can share one normalized numpy buffer per resolved asset path
* `ProductionConfig` may override both the voice directory and the sounds directory used for document-authored relative asset references
* `ProductionConfig` also carries optional debug categories and a debug log path for render-time instrumentation

The important boundary is that plans create semantic requests and resources fulfill them. Higher-level planning code should not embed model-specific batching or loading mechanics.

### Per-script engine parameters and performance conventions

`<script tts="engine:bare key=value">` selects the case-normalized engine name;
the suffix is whitespace-separated tokens, without quoting. Bare keys map to
`true`; explicit values remain strings (including `false`). Parameter names and
values retain their case. Boolean presence semantics and validation belong to
the engine. `ScriptRenderRequest.parameters` carries the mapping per request,
never as mutable configuration on a shared resource. Cache identity sorts keys;
an empty mapping is omitted to preserve existing cache identities exactly.
The additive `engine_parameters` capability enables the optional `parameters`
dictionary on both batch and stream requests. Nonempty unsupported parameters
raise rather than being silently ignored. Requests with different parameters
still share the selected proxy resource, container, and batching machinery.

Performance cues are engine-specific and evolving: leading `(...)` and `[...]`
may represent instructions or conditioning rather than speech. Engines may
support speaker-local conditioning that replaces the entire previous set,
persists within the script until replaced, and is cleared by `[]`; other
engines interpret cues only on the current line. Scoped `[+tag]...[-tag]`
provides an escape for explicitly scoped native controls where supported.
The shared layer preserves authored cues; engine adapters own their
interpretation and document their behavior in their engine README.


## Rendering layer

`RenderResult` is the common audio result type for renderable plans.

Current rendering contract:

* `RenderResult.audio` is a contiguous `float32` numpy array
* current internal render results are already in production format
* `ProductionResult` is the top-level rendered output type
* `render_from_input()` constructs a `ProductionResult` from an already-final WAV only when its sample rate and channel count match `ProductionConfig`; this is the supported boundary for re-encoding a prior render without running the plan again
* effect processing mutates the `RenderResult.audio` buffer in place and does not carry separate timing metadata in the result object
* per-node `effect` expressions run after `gain` and before `pan`; they are separate from compose-local preset buses
* inline sounds currently splice into dialogue at forced-alignment cut points by slicing the rendered speech and composing the inserted sounds into the same timeline

Current production behavior is layout-driven timeline composition of rendered script results.

Current layout and render contract:

* `AudioPlan.layout()` computes one node's intrinsic inner-geometry facts:
  * `inner_first`
  * `inner_last`
  * `advance`
  * `natural_length`
  * `mark_positions`
* `ComposeAudioPlan.layout()` additionally computes child placement in outer geometry:
  * `start`
  * `end`
  * `length`
* `length` is the child's resolved outer span, so `length == end - start`
* automatic child placement advances the composition cursor to the child's resolved `end`
* `advance` is the endpoint in a plan's local timeline that it recommends for automatic parent placement; the parent initially resolves `end` as `start + advance`
* `advance` may differ from `inner_last` when rendered content extends beyond the layout span established by children
* `start` and `end` are in the parent's geometry; `natural_length` is in the node's own natural sample geometry
* `pre_gap` is a left-side expression whose evaluated value offsets an automatic child from the incoming cursor; its resolved numeric value is available as `pre_gap` to right-side expressions
* `post_gap` is an authored input that contributes to layout, but composition after layout uses resolved `start`, `end`, and `length`
* `incoming_marks(...)` is the interface for parent-scope inherited marks
* each node rebases incoming marks into render-time geometry, preserving local marks over inherited ones
* each node derives `render_mark_positions` by combining `mark_positions` with incoming marks and rebasing through `inner_first`, so render-time automation sees natural sample geometry where `0 == inner_first`
* `pan` expressions are evaluated against those render-time locals, coerced to an array-valued expression, clipped to `[-1, 1]`, and then applied as stereo attenuation where the near side stays at full scale and the far side follows the current linear falloff to silence
* name bubbling and pre-layout cut lookup use `AudioPlan.mark_names`
* the final production result is then passed through the `master` preset

## Expression layer

Expression support is intentionally narrow.

Current expression contract:

* `eval_expression(text, locals, return_type)` parses one Python expression with `ast.parse(..., mode="eval")`, validates the allowed syntax, evaluates it with no builtins, and then applies `return_type`
* the currently allowed surface is numeric constants, names, unary `+`/`-`, binary operators, and direct function calls
* the current global helpers are `line(...)`, `min(...)`, and `max(...)`
* `ArrayExpression` is the abstract base for expressions that expand to one float32 array for a requested frame count
* `LineExpression` builds arrays from variadic piecewise-linear frame/value control points plus an optional virtual end point at the requested output size
* `LineExpression` accepts control points outside the requested output interval and clips or truncates them when expanding to the requested size
* `coerce_array_exp` preserves `ArrayExpression` values and wraps plain numbers as constant `line(number)` expressions
* `coerce_real` is the scalar companion used by layout-time expression evaluation

Current expression scopes:

* render-time automation expressions such as `gain` and `pan` evaluate against `render_mark_positions`
* render-time marks are exposed in natural sample geometry where `0 == inner_first`
* `natural_length` is available in that same geometry and is expressed in sample frames
* `s` and `seconds` are render-time aliases for one second expressed in sample frames at the production sample rate; multiplying by either produces a frame value and dividing a frame value by either produces seconds
* a render-time mark may be negative or greater than `natural_length`
* layout helpers use two mark namespaces:
  * `inner_<mark>` for marks already visible in the node's own inner geometry
  * `outer_<mark>` for marks visible in the containing scope
* loop expressions use three scopes:
  * `loop_beg` and `loop_end` evaluate in the wrapped plan's inner geometry
  * `loop_until` evaluates in the loop plan's own inner geometry
  * `loop_whole="no"` (the default) stops the loop body at `loop_until`, including during the first pass or pre-loop audio; marks after that cut are removed, and an enabled outro still appends audio after `loop_end`
  * for explicit-start loops, parent-scope marks from automatic siblings may be rebased into that same inner geometry and exposed under `inner_<mark>`
  * render-time controls on the loop plan use the loop plan's render geometry like any other plan
* `start` is the exception to the usual left-side scope rules because it defines that inner/outer coordinate transform
  it may therefore use `outer_<mark>` names but not child-local `natural_length` or `inner_*` names
* unprefixed mark names are not populated specially and therefore fail as ordinary `NameError`s if referenced

Current debug hooks:

* `compose_audio` logs the time span where each child plan's samples are placed during composition
* `forced_alignment` logs each aligned `DialogueLine` start position plus a short text preview
* `qwen_alignment` writes one JSON payload per alignment request (word timings, source text, and identity) to `OUTPUT.wav.qwen_alignment/`
* `recording_transcript` writes the ASR transcript of each declared `<recording>`'s full sound file to a `.txt` next to the sound file, even when no line selects the recording
* `vibevoice_output` writes model-native WAV artifacts for each rendered script to `OUTPUT.wav.vibevoice/`
* `whisperx` logs the alignment decision and writes the raw transcription/alignment segment payloads to `OUTPUT.wav.whisperx/`

## Effects and presets

Preset support is intentionally narrow at the interface boundary and flexible in implementation.

Current effects contract:

* `EffectStage` is the stable DSP interface; it mutates one production-format numpy buffer in place when given the output sample rate
* stage composition uses `|`, and the result is itself an `EffectStage`
* stage algebra uses `stage * control` to scale a processed stage in place and
  `stage_a + stage_b` to sum parallel branches; addition gives every branch its
  own copy of the original input, preserving order independence and preventing
  one branch from mutating another branch's source
* effect-chain expressions return the `effect_chain` expression type, which accepts any `EffectStage`; presets remain named `EffectStage` instances rather than requiring a separate runtime wrapper
* only factories explicitly decorated with `@effect_chain_function` enter `effect_chain_variables`; generic FFmpeg, numpy, scipy, and Pedalboard stage constructors are not document-visible
* the built-in mastering factory is exposed to effect expressions without exposing an authored FFmpeg graph; voice preprocessing remains internal
* the restricted expression grammar admits direct calls, named keyword arguments, strings, recursively validated tuples, `|`, and effect-stage `*` / `+`; it continues to reject attributes, subscripts, lambdas, argument unpacking, and arbitrary code
* stages may be backed by plain Python/numpy, `scipy.signal`, Pedalboard, or FFmpeg
* `control_array(value, frame_count)` is the shared implementation utility for frame-varying effect controls; it coerces numbers and `ArrayExpression` objects to a one-dimensional `float32` array with exactly one value per frame, and is deliberately not registered as a document-visible effect-chain function
* `dry()` is the identity stage used when a parallel processor needs the unmodified input, while `crossfade()` is the explicit parallel-processing primitive: both branches receive the same original input before their results are mixed
* effect parameters ending in `_mix` are independent linear amplitude coefficients; decibel-valued level automation is expressed through `gain(...)`
* render-time automation evaluates `gain` and `pan` attributes to array expressions before constructing ordinary effect stages in `radio_drama.effects`; node `effect` expressions receive the same render-time `natural_length`, `s`, `seconds`, and visible-mark variables, so those stages and other control-array parameters may use expressions such as `gain(line(...))`, `pan(line(...))`, and `crossfade(..., line(...))`
* preset names are validated against the production's injected registry while processing audio attrs and are consumed later by an injectable `EffectMixer` using that same registry
* the production master is also resolved through the production registry, so `<preset-map>` may replace `master`
* unknown preset names are document errors attached to the originating audio node

Current built-in presets:

* `master`: the production-level mastering stage
* `narrator`, `thoughts`: inner-monologue or produced narration variants with center-focused stereo, stronger leveling, and abstract ambience
* `narrator_nofocus`: the `narrator` voicing without the center-focusing mid/side stage, useful when later automation such as `pan` should control image placement
* `outdoor1`: a lighter open-air variant with extra width and sparse reflections
* `outdoor2`: a deliberately obvious outdoor diagnostic variant with wider stereo, audible noise bed, and a strong echo tail
* `indoor1`, `indoor2`: room-bound variants with stronger early reflections and a slightly more centered image
* `phone`: a narrow-band, mid-forward telephone/comm variant with heavier leveling, very narrow stereo, and a small hiss bed

## Backend preview service

The preset-preview backend is a thin diagnostic layer above the existing planning and effects interfaces.

Current backend contract:

* `python -m radio_drama.backend <production_xml>` renders the production once at startup into an in-memory `RenderResult`; optional `--cut-before` and `--cut-after` mark bounds are applied to the shared production plan before that render
* `GET /api/status` exposes the base audio filename, duration, sample rate, and available preset expressions; `POST /api/apply-expression` evaluates a preview expression against a copy of the base render and returns its cached audio key
* the backend retains the production-scoped `EffectChainRegistry` after planning, so preview expressions use built-ins and `<preset-map>` additions or replacements from the production rather than a separate preset catalog
* expression evaluation uses the same `EffectStage` interface as document-driven render-time presets; cached WAV identities include the base audio, sample rate, production presets, and expression
* `/api/cache` serves the unprocessed `_base.wav` and complete expression WAVs with HTTP Range support; playback seeking is handled by the client, and the apply request’s `from_time` field is informational

The backend exists to make preset evaluation easier. It should stay narrow and should not grow a second planning or rendering path separate from the main Python interfaces.

## Testing architecture

Default `pytest` runs should stay fast and should not require the live model.

Current testing contract:

* live tests are marked `live` and run only with `pytest --run-live`
* default test runs skip live tests
* cache-aware testing sits at model/resource boundaries rather than inside plans
* each live resource may have a cache-aware pytest substitute that preserves the same public contract
* cache metadata is structural rather than waveform-based
* plans and higher-level composition code should be testable against either the real resource or its cache-backed substitute without changing plan logic

Current cache/live modes:

* `live`: if metadata is missing, run the real resource, persist structural metadata, and return either a synthetic structural replay or the real structural result, depending on the resource contract under test
* `cache`: if metadata is missing, skip the test

Current cache-backed resources follow the same broad pattern:

* `CachedVibeVoiceResource` sits at the `VibeVoiceResource` boundary
  it persists enough metadata to replay the production-facing render contract without rerunning the speech model
* `CachedQwenTtsResource` sits at the `QwenTtsResource` boundary
  it persists enough metadata to replay the production-facing render contract without rerunning the Qwen speech model
* `CachedForcedAlignmentResource` sits at the neutral resource boundary
  it persists alignment evidence so replay exercises real line and mark projection

For the current implementation, cached metadata is resource-specific:

* VibeVoice cache metadata includes model-native sample rate and frame count
* Qwen TTS cache metadata includes model-native sample rate and frame count
* alignment replay metadata includes words, clauses, original preferred clauses, source text, language and estimated status; keys include audio, transcript kind, word requirements and backend identity

This keeps tests focused on structural behavior such as batching, ordering, output-format conversion, and alignment cut points rather than exact waveform reproduction.

## Document model growth

The current document schema is intentionally small. Future work may add richer structure above scripts, such as scenes, processors, effects, or asset references. Those additions should extend the semantic node tree rather than introducing a separate global planner.

## Resource growth

The current resource layer is centered on VibeVoice. Future model integrations should follow the same broad shape:

* semantic request objects created by plans
* shared resources that own model lifecycle and batching
* rendered results returned in production format

## Rendering growth

The current renderer already composes clips from stored layout state, mixes non-`master` presets through compose-local preset buses, and applies `master` at the production boundary. Future rendering work may add:

* non-zero gap and margin handling
* overlapping or mixed clips
* scene transitions
* production-level effects and mastering passes
* alignment-aware composition
* preset stacks as first-class bus keys rather than one-name preset assignments
* preset continuity across compose boundaries when adjacent composed children share the same preset stack
* more sophisticated bus routing or sidechain-style interactions between sibling presets

## Testing growth

The cache-backed resource tests are the basis for longer-term model-backed testing. Future resources should follow the same shape: keep the live implementation narrow, add a cache-aware substitute at the same boundary, and persist only the structural outputs that higher layers depend on. Future cache metadata will likely grow to include structural outputs such as:

* margins and gaps
* alignment points
* other model-derived timing metadata

As those features appear, tests should continue to prefer structural metadata over waveform snapshots.
