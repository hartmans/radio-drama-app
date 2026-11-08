# Drama 3 proxy engine

This engine serves Fish Audio's
[Drama 3](https://huggingface.co/fishaudio/drama-3) — a large multi-character
text-to-speech model — through
[SGLang-Omni](https://sgl-project.github.io/sglang-omni/). The application
launches the engine's container from `tts.toml`; the container runs its own
serving process and returns rendered audio to the app.

## License — review before you use it

Drama 3 is distributed under the **Fish Audio Community License**, and that
license governs the audio this engine produces. **Commercial use of generated
output requires compliance with the community license.** Read the current
license before you use this engine or ship any audio it generates, and re-read
it whenever the model is updated — the terms can change between releases.

https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE

## Multi-speaker scenes

A scene is rendered as a single request: the app sends the whole scene's
dialogue at once, so every speaker in the scene is generated together with
cross-speaker context rather than line by line. Each distinct voice is cloned
from its reference clip, and a voice that speaks in several scenes is encoded
once per batch instead of once per line.

## Performance tags

You can mark delivery events inline in a line's text, where the event should
land. The tags are rendered as performance and are not read aloud:

```
[sighs] Fine. If we miss it, it's on you. [laughs] Well, maybe that's fair.
```

Common tags include `[laugh]`, `[frightened]`, `[sighs]`, and `[laughs]`.

A line may also carry a leading `(instruction)` — the convention the voxcpm2
scripts use. This engine translates that into a bracketed tag automatically, so
the same scripts work for both voxcpm2 and Drama 3:

```
(frightened) Run!      →      [frightened] Run!
```

## Batching and timing

Scenes from one render batch run concurrently on the server, up to its
concurrent-request cap. A scene returns as a single audio block, so this engine
reports no native per-line timing; when a downstream step needs it — an
AudioPlan mix, per-speaker presets — the app derives line timing by forced
alignment. A single request generates at most a fixed number of codec frames
(server default about 95 s of audio), so a scene longer than that is truncated.

## Offline runtime

The model checkpoint and its vocoder codec are not baked into the image. The
runtime container is offline and reads both from a mounted Hugging Face cache;
the `download` target populates that cache once, over the network. After
download, the engine runs with no network connection.

A smaller `int4` checkpoint (`fishaudio/drama-3-int4`, about 20.8 GB of weights
instead of 37.0 GB) is available through the `download-int4` target if you need
less GPU memory.

## GPU memory

Drama 3 runs three stages on one GPU — the language-model engine (weights and
cache), the reference encoder, and the vocoder — each with its own memory
budget. The server checks at startup that the three fit the card. On a GPU
shared with other workloads, lower the budgets so their total leaves headroom;
the commented block in `tts.toml.example` shows a working layout for a ~96 GB
GPU with about half the memory already in use. If startup reports a memory
failure, lower the engine budget first (it owns the weights) or use the `int4`
checkpoint.

## Building and using it

From the repository root:

```console
just -f tts_engines/drama3/justfile build
just -f tts_engines/drama3/justfile download
```

The base image is large; point `TMPDIR` at a filesystem with substantial free
space and make sure Podman's graph root has room for the unpacked layers.

Then copy `tts.toml.example` into your config
(`$XDG_CONFIG_HOME/radio-drama/tts.toml`), create the mounted host cache
directory, and select the engine with `<production tts="drama3">` or
`<script tts="drama3">`.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `D3_MODEL` | `fishaudio/drama-3` | Checkpoint id or local directory. |
| `D3_PORT` | `8000` | Loopback port of the serving process. |
| `D3_TTS_BATCH_MAX_ITEMS` | `1024` | Scenes per batch call / server batch cap. |
| `D3_MAX_RUNNING_REQUESTS` | unset (16) | Engine concurrent-request cap. |
| `D3_ENGINE_GPU_MEMORY_FRACTION` | unset (0.70) | Engine budget, fraction of GPU memory. |
| `D3_VOCODER_GPU_MEMORY_FRACTION` | unset (0.10) | Vocoder budget, fraction of GPU memory. |
| `D3_PREPROCESSING_RESERVE_BYTES` | unset (6GiB) | Reference-encoder reserve. |
| `D3_TEMPERATURE` / `D3_TOP_P` / `D3_TOP_K` | `1.0` / `0.9` / `30` | Sampling; `D3_TOP_K=0` omits the cap. |
| `D3_MAX_NEW_TOKENS` | unset | Per-scene codec-frame cap (within the server's cap). |
| `D3_STARTUP_TIMEOUT_SECONDS` | `1800` | Max wait for the server to become ready. |

Unset tuning variables leave the SGLang-Omni defaults in place; the serve
command only names the flags the deployment overrides. The server's full log is
on the container's stderr, where `podman logs` shows it.

## Note for maintainers

Two local patches are applied to the pinned commit at build time:

- `multi-speaker.patch` (SGLang-Omni PR #3382) removes the upstream
  restriction that only speaker `0` is supported, enabling `<|speaker:N|>`
  tags. When the PR merges upstream, bump `SGLANG_OMNI_COMMIT` past the merge
  and drop the file and its apply step.
- `scene-length.patch` disables the upstream 4096-character input guard so a
  long scene (one request) is accepted; the model's context window bounds
  input. Re-verify both patches against the new commit when bumping the pin.
