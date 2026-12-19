# OpenAI-compatible speech servers

Define engines in `$XDG_CONFIG_HOME/radio-drama/tts.toml` (default
`~/.config/radio-drama/tts.toml`). Each entry needs exactly one of `image`
(Podman) or `base_url` (native HTTP). For example, select this engine with
`<script tts="vox">` or `<production tts="vox">`.

```toml
[tts.vox]
base_url = "http://127.0.0.1:8080/v1"
model = "vox"
extra_body = { flow_steps = 20, cfg_scale = 2.0 }

# Omit both lines to use an existing server. VoxCPM2 needs the model and its
# mmproj (for example from ggml-org/VoxCPM2-GGUF); the alias matches model.
command = ["llama-server", "-m", "/models/VoxCPM2-Q8_0.gguf", "-mm", "/models/mmproj-VoxCPM2-BF16.gguf", "--alias", "vox", "--host", "127.0.0.1", "--port", "8080", "-ngl", "99"]
# Optional llama.cpp runtime knobs: swap to system RAM when VRAM runs out
# (integrated GPUs), and skip graph capture.
environment = { GGML_CUDA_ENABLE_UNIFIED_MEMORY = "1", GGML_CUDA_DISABLE_GRAPHS = "1" }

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
