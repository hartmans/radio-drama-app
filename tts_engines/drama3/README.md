# Drama 3

## License — read before generating audio

The **Fish Audio Community License governs the generated audio**. Commercial use
of output requires compliance with that license. Read the [model license](https://huggingface.co/PedroMarinhoDev/Drama-3-ComfyUI/blob/main/LICENSE)
before using or distributing audio, and **re-read it whenever you update the
model**. See also the upstream [NOTICE](https://github.com/PedroMarinhoDev/ComfyUI-Drama3/blob/main/NOTICE)
for the node code's GPLv3 and other component licenses.

Drama 3 generates a scene with cloned character voices through
[ComfyUI-Drama3](https://github.com/PedroMarinhoDev/ComfyUI-Drama3). Supply clean
voice-reference recordings with exact transcripts. Up to sixteen voices can
participate in a scene.

## Install and select

From the repository root:

```console
just -f tts_engines/drama3/justfile build
just -f tts_engines/drama3/justfile download
```

Build requires room for a CUDA image in rootless Podman's storage. Download
requires about 41 GB for the latest root-level FP8-expert/BF16 model and codec
in `/srv/ai/huggingface-cache` (override with `D3_HF_CACHE`). It does not download
the older `v1/` weights or an ASR model. Existing checkpoints are not deleted.
After download, inference runs offline (`network = "none"`); the internal
ComfyUI server listens only on the container's loopback interface.

Merge `tts.toml.example` into `~/.config/radio-drama/tts.toml`, retaining your
local GPU selection and cache mount. Then choose `<script tts="drama3">`.
The default mode is **both**. A scene is submitted as one workflow so generation
can preserve upstream context across lines.

## Per-script generation modes

Use one optional presence flag; specifying more than one is an error:

```xml
<script tts="drama3: both">Alice: Are you coming?</script>
<script tts="drama3: line">Alice: I'll wait here.</script>
<script tts="drama3: single">Alice: Don't be long.</script>
<script tts="drama3: together">Alice: Let's go.</script>
```

- **both** (default): each line hears its speaker's earlier takes and the
  immediately preceding take, including another character's response.
- **line**: each line hears only its own speaker's references and earlier takes.
- **single**: generate each speaker's lines together, then restore scene order.
- **together**: generate multi-speaker dialogue jointly.

Flags select by presence, not by their textual value. Options belong to each
request and do not become persistent instructions for later scenes.

## Performance directions

Bracket cues pass through unchanged; a leading parenthesis becomes brackets:

```text
(frightened) Run!                       → [frightened] Run!
[laugh] That's what you thought.
[+whisper]Keep this quiet.[-whisper] Now speak normally.
[+your-custom-style]An acted phrase.[-your-custom-style]
```

Scoped escapes become native `<whisper>…</whisper>` (or your chosen tag).
Names are not limited to a preset list. Nest scopes properly and close them on
the same authored line. Mid-line parentheses stay literal. Directions influence
performance but do not guarantee a particular result.

## Tuning and timing

Set environment values in your local engine section:

| Variable | Default | Purpose |
|---|---|---|
| `D3_EXPERTS` | `in VRAM` | Upstream expert placement; `in RAM` enables host offload. |
| `D3_EXPERT_CACHE_GB` | `0` | Upstream VRAM cache size for RAM experts; zero chooses available space. |
| `D3_VOICE_GUIDANCE` | `0` | Contrastive guidance in both/together, 0–3; try 1, at roughly twice inference work. |
| `D3_TEMPERATURE` / `D3_TOP_P` / `D3_TOP_K` | `1` / `0.9` / `0` | Upstream sampling defaults; zero top-k means unrestricted. |
| `D3_SEED` | `0` | Generation seed. |
| `D3_MAX_FRAMES` | `0` | Per-chunk generation cap; zero sizes it from text. |
| `D3_REPEATABLE_TAKES` | `0` | Upstream repeatability option (`1` enables). |
| `D3_STARTUP_TIMEOUT_SECONDS` | `300` | ComfyUI startup limit. |
| `D3_REQUEST_TIMEOUT_SECONDS` | `7200` | Scene generation limit. |

Use your existing `CUDA_VISIBLE_DEVICES` selection. Do not change another
workload to fit this model without explicitly choosing a new memory layout.
Full resident weights need around 39 GB plus generation/decode headroom. RAM
offload instead needs enough host memory for the model and pinned experts.

Within-script generation is sequential (`lines_at_once=1`) so every take can
hear completed history. The pinned upstream node accepts one script and owns one
model session. Its batched generation primitive is used for lines of that script
(or guidance branches), not a supported cross-script inference scheduler. This
adapter processes independent scripts sequentially; ComfyUI's workflow queue is
not inference batching. No concurrent shared-model execution is attempted.

Native timing is returned at 44.1 kHz, with 2048 samples per codec frame. Export
adds no stock 300 ms take gaps and does not shorten pauses. Ignored/empty lines
receive zero-duration spans. When separators merge authored lines but content
remains intact and in scene order, export omits native timing and the app uses
shared forced alignment. In **single** mode missing separators remain an error:
per-speaker generation cannot reliably reconstruct scene order without them.
Missing/misordered content and decoder/frame mismatches are always errors.
Similar reference voices can still blend; compare modes by listening.
