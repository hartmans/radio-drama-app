# Radio Drama App

This app renders a production XML document into a WAV, FLAC, MP3, or Ogg radio drama. It can also launch a FastAPI backend plus a small React preview frontend for comparing render-time presets.

## Quick Start

```console
python -mvenv .venv
.venv/bin/python -m pip install ~/ai/Qwen3-TTS
.venv/bin/python -m pip install .
```
For native Transformers VibeVoice, set `VIBEVOICE_RESET=1` to clear its acoustic and semantic streaming
caches at each generated audio segment end. The default is `0` (disabled);
only `0` and `1` are accepted. Segment ends need not coincide with speaker or
dialogue line changes. VibeVoice synthesis displays generation progress.

VibeVoice uses native Transformers 5.17+ and the Hugging Face checkpoint
[`bezzam/VibeVoice-7B-hf`](https://huggingface.co/bezzam/VibeVoice-7B-hf), downloaded
on first synthesis. No VibeVoice source checkout is required. `--model-file`
accepts another Transformers-compatible model ID or local directory.

`--upstream-vibevoice` instead selects the installed original VibeVoice package,
using `/srv/ai/models/vibevoice/vibevoice-large` unless `--model-file` is supplied.
Use the upstream checkout with Transformers 4/5 compatibility support. Install it
into the selected environment without changing that environment's dependencies:

```console
~/venv/bin/python -m pip install --no-deps -e ~/ai/vibevoice
```

For the existing older environment, run from this source checkout (the project's
normal package dependencies require modern Transformers):

```console
~/ai/vibevoice/.venv/bin/python radio_drama_app.py INPUT.xml --upstream-vibevoice --alignment-backend whisperx
~/venv/bin/python radio_drama_app.py INPUT.xml --upstream-vibevoice --alignment-backend qwen
VIBEVOICE_RESET=0 ~/venv/bin/python radio_drama_app.py INPUT.xml --alignment-backend qwen
VIBEVOICE_RESET=1 ~/venv/bin/python radio_drama_app.py INPUT.xml --alignment-backend qwen
```

Alignment selection is independent of the VibeVoice implementation; available
backends depend on the environment. Upstream retains its own segment-reset
behavior and does not read `VIBEVOICE_RESET`. Both implementations reuse the
same accepted script-audio cache: use different `--output` paths for comparison
runs, or remove the cached clip to request regeneration. Run the implementations
in separate processes because upstream registers its own Transformers models.

Qwen TTS requires a version compatible with modern Transformers. This workspace
uses the patched checkout at `~/ai/Qwen3-TTS`, installed in `~/venv`; the PyPI
`qwen-tts` 0.1.1 release pins Transformers 4.57.3 and cannot satisfy these requirements.
Install the compatible checkout before installing this project:

```console
python -m pip install ~/ai/Qwen3-TTS
python -m pip install .
```

The installed renderer is `radio_drama_app`. For an uninstalled checkout,
`python /path/to/radio-drama-app/radio_drama_app.py ...` selects the source tree;
its Python environment must already have the dependencies.

Render the included demo:

```bash
.venv/bin/radio_drama_app \
  demo.xml \
  --voice-dir example_voices \
  --sounds-dir example_sounds \
  --output demo.wav
```

You probably don't want the preset preview backend; it is mostly there for debugging effects chains. But you could launch it:

```bash
.venv/bin/python -m radio_drama.backend \
  demo.xml \
  --voice-dir example_voices \
  --sounds-dir example_sounds
```

The cut options are optional. Each names a `<mark>` and limits the base audio,
and therefore every expression preview, to that part of the production. For
example, add `--cut-before START_MARK --cut-after END_MARK` to the command.

Start the frontend:

```bash
cd frontend
npm run dev
```

The demo frontend is keyboard driven:

* `p` restarts playback from the beginning
* `s` stops playback
* `0` selects dry output
* `1` through `6` select the preview presets

## OpenAI-compatible speech servers

Define engines in `$XDG_CONFIG_HOME/radio-drama/tts.toml` (default
`~/.config/radio-drama/tts.toml`). Each entry needs exactly one of `image`
(Podman) or `base_url` (native HTTP). For example, select this engine with
`<script tts="vox">` or `<production tts="vox">`.

```toml
[tts.vox]
base_url = "http://127.0.0.1:8080/v1"
model = "vox"
extra_body = { flow_steps = 20, cfg_scale = 2.0 }

# Omit both lines to use an existing server.
command = ["llama-server", "--port", "8080", "--alias", "vox", "-m", "/models/vox.gguf", "--mmproj", "/models/mmproj-vox.gguf"]
environment = { CUDA_VISIBLE_DEVICES = "0" }

[tts.qwen_http]
base_url = "http://127.0.0.1:8081/v1"
model = "qwen3-tts"
needs_transcript = true
```

The adapter appends `/audio/speech` to the API root. The model defaults to
the lowercased engine name. Set `api_key` for bearer authentication (default
`"notneeded"`). A managed command runs as an argument array without a shell,
inherits the environment plus the overrides shown above, starts at the first
uncached synthesis, and stops when the injector closes. Give it a dedicated
port. Startup probes `GET /models`. The `startup_timeout` and HTTP `timeout`
settings are in seconds and both default to 300.

By default the server receives each speaker's preprocessed recording via
llama.cpp's `speaker_ref_b64` extension. Only use trusted servers. Set
`needs_transcript = true` for `speaker_ref_text` with Qwen3-TTS Base.
For in-context cloning use a reference of at most 30 seconds and an mmproj
with the speech tokenizer encoder. For a standard OpenAI-compatible service,
set e.g. `voice = "ash"` to use one named voice for all speakers without
uploading any recordings. The XML still needs a speaker map.

A leading `(quiet)` directs the line using the original voice. In cloning mode
the adapter sends the direction in the text, then uses the resulting audio
as that speaker's fixed reference until another direction or a reset.
This approximates VoxCPM2 continuation. Use directions only with models
that understand them. In named-voice mode the adapter repeats the direction
in the API's `instructions` field, which some servers (including llama.cpp)
ignore. Both `()` and `[]` reset to the original voice. A cue alone updates
the next line without speaking. Each script starts fresh.

The adapter requests WAV one line at a time and uses the app's whole-script
streaming fallback. Use `extra_body` for server-specific settings. Per-script
engine parameters are unsupported. Use a new engine name or clear the speech
cache after changing a model or its settings.

## Example Assets

The repository includes a small self-contained demo set:

* voices in `example_voices/`
* sounds in `example_sounds/`
* a production document in `demo.xml`

`demo.xml` uses relative voice names from `example_voices/` and relative sound names from `example_sounds/`, so the render commands above work directly.

## Command-Line Rendering

The installed renderer is `radio_drama_app`; `radio_drama_app.py` is its source-tree helper.

```bash
~/venv/bin/python radio_drama_app.py INPUT.xml [options]
```

Forced alignment and reference-voice ASR default to Qwen. Select
`--alignment-backend whisperx` to use WhisperX instead.

Useful options:

* `--voice-dir PATH`: directory containing reference voice files
* `--sounds-dir PATH`: directory searched recursively for relative `<sound>` references
* `--output PATH`: output path ending in `.wav`, `.flac`, `.mp3`, `.ogg`, or `.m4a`; defaults to `INPUT.wav`
* `--output-type TYPE`: use the input filename stem with output type `wav`, `flac`, `mp3`, `ogg`, or `m4a`; mutually exclusive with `--output`
* `--input PATH`: reuse an existing final WAV instead of rendering the production; its sample rate and channels must match the configured production format
* `--no-wav`: suppress the companion WAV normally written with a non-WAV output; implied by `--input`
* `--podcast`: write a sibling staticsite Markdown page (`episode.flac` produces `episode.md`); requires `guid` in `<frontmatter>`
* `--output-sample-rate N`: override the production sample rate
* `--output-channels N`: override the output channel count
* `--model-file ID_OR_PATH`: override the VibeVoice Hugging Face checkpoint or directory
* `--upstream-vibevoice`: use the original VibeVoice package instead of native Transformers VibeVoice
* `--batch-size N`, `--device NAME`, `--cfg-scale X`, `--ddpm-inference-steps N`: VibeVoice overrides

If `--sounds-dir` is not supplied, relative sound references are resolved under a `sounds/` directory next to the XML file.
When the selected output is FLAC, MP3, Ogg, or M4A, the renderer also writes
a WAV with the same stem by default. Supplying `--input` avoids rewriting that
source WAV while allowing another output encoding and its metadata to be made.

The production speech cache always uses the encoding-independent name
`INPUT.wav.cache`. Thus rendering `INPUT.mp3`, `INPUT.flac`, `INPUT.ogg`, and
`INPUT.m4a` reuses the same cache. Ogg output currently uses Vorbis quality
8.5. M4A output uses AAC-LC at 128 kbps with an MPEG-4 fast-start layout.

## Current XML Schema

The current schema is intentionally small.

### `<production>`

`<production>` is the root element.

Current children:

* zero or one `<speaker-map>`
* zero or one `<frontmatter>`
* any number of audio-producing child elements or `<mark>` elements
* today, those audio-producing elements are `<script>` and `<sound>`

Example:

```xml
<production>
  <speaker-map>
    judge: judge2
    prosecutor: lawyer1
    defense: lawyer2
  </speaker-map>

  <script preset="narrator" post_gap="0.75">
    judge: The courtroom was already tense before the first objection.
  </script>

  <sound ref="gavel" />
</production>
```

### `<frontmatter>`

`<frontmatter>` contains optional YAML metadata for the rendered episode. All
fields are optional. `credits` is a list of display strings whose spelling and
capitalization are preserved. For FLAC, MP3, Ogg, and M4A output, authored
credits and automatically discovered Freesound attribution are embedded in the audio
as minimal, plain-text-readable Markdown. MP3 and M4A store the block in their
comment fields; FLAC and Ogg use a separate `CREDITS` Vorbis comment so their
`DESCRIPTION` remains the episode synopsis. WAV output does not embed front
matter.

```xml
<frontmatter>
  series: Nothing but the Succubus
  episode: 3
  title: Mysterious Mister X
  artist: BlindDancer AI
  credits:
    - Qwen TTS Voice Design
    - MOSS Voice Design
  description: The third episode of Nothing but the Succubus.
  season: 1
  artwork: artwork/nothing_but_the_succubus.jpg
  guid: 3478d53c-9a7e-4e8d-a54a-25f979e0b459
  copyright: Copyright 2026 BlindDancer AI
  date: 2026-09-02
</frontmatter>
```

The supported fields are `series`, `episode`, `title`, `artist`, `credits`,
`description`, `season`, `artwork`, `guid`, `copyright`, and `date`. Artwork may
be a JPEG or PNG path and is resolved relative to the production XML file. It
is embedded as front-cover art in FLAC, MP3, Ogg, and M4A output. Dates must be
authored as `YYYY-MM-DD`; rendering never substitutes the current date. Series
and episode metadata use the conventional album and track fields in each
output format; season uses the disc field.

With `--podcast`, the Markdown sidecar contains staticsite YAML metadata for
the audio filename, generated duration, stable GUID, and the authored episode
fields. Its show notes—and the sidecar's `description` value—combine the
episode description, authored credits, and discovered sound credits. Generate
a UUIDv4 to paste into a new episode with:

```bash
python -m radio_drama.podcast_guid
```

Freesound credits can also be printed without rendering audio:

```bash
python -m radio_drama.freesound INPUT.xml --voice-dir voices
python -m radio_drama.freesound INPUT.xml --voice-dir voices --minimal
```

The default form uses Markdown links. `--minimal` produces the same
plain-text-friendly form used in embedded comments.

### `<speaker-map>`

`<speaker-map>` contains YAML mapping authored speaker names to voice references.

Example:

```xml
<speaker-map>
  judge: judge2
  prosecutor: lawyer1
  defense: lawyer2
</speaker-map>
```

Voice references are resolved from `--voice-dir` when provided, or from the default `./voices` directory otherwise. File stems such as `judge2` are accepted.

### `<script>`

`<script>` is a renderable dialogue block.

Supported attributes:

* `start="EXPR"`: explicit outer-geometry placement in the parent composition
* `end="EXPR"`: explicit outer-geometry end position in the parent composition
* `preset="NAME"`: routes this node's rendered audio into the named preset bus at the nearest enclosing compose
* `gain="EXPR"`: post-render gain automation in decibels
* `pre_gap="EXPR"`: time before the audio occupies space in its parent composition
* `post_gap="SECONDS"`: time after the audio occupies space in its parent composition
* `length="EXPR"`: explicit occupied length in the parent composition
* `pan="EXPR"`: stereo automation evaluated against render-time mark positions
* `first_mark="NAME"`: introduces a mark at the node's natural first boundary
* `last_mark="NAME"`: introduces a mark at the node's natural last boundary
* `loop_beg="EXPR"` / `loop_end="EXPR"`: choose the inner-time slice that should repeat
* `loop_loops="NUMBER"`: repeat count after the first pass through the loop body
* `loop_until="EXPR"`: keep repeating until this inner-time position is reached
* `loop_silence="SECONDS"`: silence inserted between loop iterations
* `loop_outro="BOOL"`: append wrapped audio after `loop_end`, including when the first pass is trimmed; the outro may extend the audio past `loop_until`
* `loop_whole="extend|shorten|no"`: when `loop_until` lands mid-cycle, either extend to the next whole cycle, shorten to the previous whole cycle, or stop at `loop_until`, even during the first pass (`no`, the default)

Current rules:

* `start` and `pre_gap` are mutually exclusive
* `length` and `post_gap` are mutually exclusive
* `loop_until` and `loop_loops` are mutually exclusive
* `length` must be non-negative
* `pre_gap` is a seconds-valued expression and may be negative; `post_gap` is measured in seconds and may be negative
* `loop_silence` must be non-negative
* `start` is special because it defines the mapping from parent time into the node's inner time, so `start` expressions may use `outer_<mark>` names but not child-local `natural_length` or `inner_<mark>` names
* dialogue lines use `Speaker: text`
* a leading `<recording>` element declares a recorded source, named by a single-letter `source` name, a `speaker` alias, or both (at least one is required)
* a speaker selector chooses the source: `~Speaker: text` (or `<line speaker="~Speaker">text</line>`) selects the recording declared with `speaker="Speaker"`, and `a~Speaker: text` (or `<line speaker="a~Speaker">text</line>`) selects the recording declared with `source="a"` regardless of the speaker name; a plain speaker name selects TTS
* when a script mixes sources, the complete dialogue remains in the TTS request for context, while only TTS-selected lines use synthesized audio; forced alignment for a recording receives only that recording's selected dialogue
* each recording's alignment projects inline audio and marks only while the most recent dialogue line selects that recording; a line from another source switches subsequent inline events out of its projection until a line returns to it
* `<script-gap>` defaults to `mode="exclude"`, which cuts the preceding recording at its dialogue line's aligned end; `mode="include"` keeps recorded material until the next same-source line's aligned start, or through the end of the recording when there is no later same-source line
* source transitions between recordings — or between a recording and TTS — cut the outgoing source tightly at the preceding line's aligned end without resetting alignment; a recording that never transitions out plays through the end of that recording
* continuation lines are folded into the previous dialogue line
* blank lines become paragraph breaks within the same speaker turn
* a script may be empty
* a script may contain nested `<sound>`, `<script>`, `<mark>`, and `<ignore>` elements in document order
* a script may also contain `<line speaker="...">...</line>` elements in document order
* `<ignore>` dialogue is included in the speech-model render request and then sliced back out of the final script audio
* nested preset-bearing audio nodes stay in the same compose scope; the nearest enclosing compose applies one preset bus per preset name before the final mix
* `loop_until` is usually most useful on an explicit-start node that should keep looping under later automatic dialogue
* in `loop_until`, use `inner_<mark>` names; when an explicit-start loop is laid out after automatic siblings, later parent-scope marks are rebased into the loop's own inner time under that `inner_` prefix

Example:

```xml
<script preset="indoor2" post_gap="0.5">
  judge: Be seated.
  <sound ref="gavel" post_gap="-0.3" />
  prosecutor: The state is ready, your honor.
</script>
```

Mixed recorded and synthesized dialogue example:

```xml
<script>
  <recording speaker="alice" ref="alice-take.wav" from="12s" gain="-2db" />
  narrator: Alice waited for the verdict.
  ~alice: I already know what it will be.
  narrator: Nobody in the room believed her.
</script>
```

All `<recording>` elements must precede the other element children of their script. `<sound-script>` is no longer supported; ordinary nested `<sound>` elements continue to insert inline audio.

To retain a recorded reaction or pause while a TTS line is inserted, use an
including script gap:

```xml
<script>
  <recording speaker="alice" ref="alice-take.wav" />
  ~alice: I already know what it will be.
  <script-gap mode="include" />
  narrator: Nobody in the room believed her.
  ~alice: You never do.
</script>
```

Practical loop example:

```xml
<production>
  <speaker-map>
    narrator: judge2
  </speaker-map>

  <sound
    ref="office_roomtone"
    start="0"
    loop_beg="0"
    loop_end="3.2"
    loop_until="inner_brennan_office"
    loop_whole="extend"
    preset="indoor2"
  />

  <script>
    narrator: Brennan opened the folder and stopped talking for a moment.
    <mark id="brennan_office" />
    narrator: Then he finally looked up.
  </script>
</production>
```

That pattern means:

* start the looping bed immediately
* keep repeating the `0` to `3.2` second region
* stop when the later `brennan_office` mark is reached in the parent composition
* because `loop_until` is written in the loop's inner time, that later parent mark appears as `inner_brennan_office`

### `<ignore>`

`<ignore>` contains dialogue guidance that should influence speech generation but not appear in the final rendered script audio.

Example:

```xml
<script preset="thoughts">
  <ignore>
    narrator: Keep this intimate and inward.
  </ignore>
  narrator: I knew the hallway was empty before I opened the door.
</script>
```

### `<line>`

`<line>` may appear inside a `<script>` to author one explicit dialogue line
without reparsing the text as `Speaker: ...`.

Example:

```xml
<script>
  narrator: The room was empty when I arrived.
  <line speaker="narrator" gain="-3" pan="line(door, -1, natural_length, 0)">
    But by then I could already hear footsteps in the hall.
  </line>
</script>
```

Current rules:

* `speaker` is required
* the text inside `<line>` is used literally and may itself begin with `Name:`
* a `<line>` with no audio attrs merges into surrounding normal dialogue
* a `<line>` with audio attrs becomes its own aligned `ScriptSlice`, so its
  audio attrs apply to that one line while the line still contributes to the
  speech-model context of surrounding dialogue
* `first_mark` and `last_mark` are ordinary audio attrs here, so they also
  force a dedicated `ScriptSlice`
* loop attrs are also ordinary audio attrs here, so they also force a
  dedicated `ScriptSlice`

### `<sound>`

`<sound>` inserts an audio asset into production composition.

Equivalent forms:

```xml
<sound ref="gavel" />
<sound>gavel</sound>
```

Supported attributes:

* `ref="NAME_OR_PATH"`: optional if the text content supplies the same value
* `from="SECONDS"`: optional trim start in source-file time
* `to="SECONDS"`: optional trim end in source-file time
* `start="EXPR"`
* `end="EXPR"`
* `gain="DB"`
* `pre_gap="EXPR"`
* `post_gap="SECONDS"`
* `length="EXPR"`
* `pan="EXPR"`
* `preset="NAME"`

Current sound resolution rules:

* absolute paths are used directly
* relative refs are searched recursively under `--sounds-dir` when provided
* otherwise, relative refs are searched recursively under `sounds/` next to the XML document
* supported extensions are `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`, and `.aac`
* the search follows symlinks
* the shallowest matching relative path wins
* if multiple matches tie for shallowest, that is a document error
* references may include path separators, for example `court/gavel`

At render time, sounds are normalized with FFmpeg `loudnorm` and converted into the production sample rate and channel layout.

### `<mark>`

`<mark>` inserts a zero-length named cut point into audio composition.

Equivalent forms:

```xml
<mark id="verdict" />
<mark>verdict</mark>
```

Marks bubble upward through enclosing audio plans when unambiguous, so `--cut-before verdict` or `--cut-after verdict` can target a mark inside a nested script.

## Expression Attributes

Current expression-driven audio attributes:

* `gain`
* `pan`
* `start`
* `end`

`gain` and `pan` evaluate at render time against visible marks in natural
sample geometry. Their `s` and `seconds` variables both represent one second in
sample frames at the production sample rate. `start` and `end` are layout-time
expressions. Unprefixed mark names are not populated specially; they simply fail
as ordinary undefined names if used.

## Current Presets

Built-in render-time presets:

* `master`
* `narrator`
* `thoughts`
* `outdoor1`
* `outdoor2`
* `indoor1`
* `indoor2`
* `phone`: for people on the other side of a phone call
* `background`: Very side-heavy mix for conversations in the background, especially under narration

`master` is reserved for the final production render. The preview frontend/backend expose `none` plus the other seven presets.

## Demo Production

`demo.xml` demonstrates:

* a `<speaker-map>`
* a `narrator` preset block
* an `indoor2` courtroom scene
* inline `<sound>` usage
* `post_gap` timing

Render it with:

```bash
~/venv/bin/python radio_drama_app.py \
  demo.xml \
  --voice-dir example_voices \
  --sounds-dir example_sounds \
  --output demo.wav
```

## Voices

Voices were produced using the VoiceDesign model from [Qwen TTS](https://github.com/QwenLLM/Qwen3-TTS)
The example sounds are from freesound.org.
* [gavel](https://freesound.org/people/Science_Witch/sounds/762733/)

## Development Style

This app was mostly vibe coded with Codex and GPT 5.4. There was initial architecture work as input to Codex, and significant code inspection and refactoring instruction to produce an extensible code base.
