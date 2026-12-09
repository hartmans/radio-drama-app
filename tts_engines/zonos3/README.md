# ZONOS3-Mini

**The [model card](https://huggingface.co/Zyphra/ZONOS3-Mini/blob/main/README.md) declares Apache-2.0; review the [Apache-2.0 license](https://www.apache.org/licenses/LICENSE-2.0) before using the model or generated audio commercially.** Commercial use must comply with applicable model/output terms; the card does not provide a separate generated-audio license. Re-read the model card and licenses whenever you update the model. The [implementation license](https://github.com/Zyphra/ZONOS3-Mini/blob/77a3bafdeb2eb2b99d1c15d2bf3339b6062bfc74/LICENSE) is MIT.

This engine clones reference voices without transcripts, using the real upstream ZONOS3-Mini CUDA server and its native steering bundle. It produces 44.1 kHz mono audio and native per-line timing. Lines are separate generations, with multiple concurrent generations scheduled together by the upstream server. No speech-recognition model is needed.

## Install

From this directory:

```sh
just build
just download
```

Both use rootless Podman. The download target is the explicit online phase, storing LM, codec, both published decoders, and speaker encoder under `/srv/ai/zonos3/huggingface`. Override `ZONOS3_CACHE` for another location, and match that location in your configuration. Build dependencies are baked into the image; normal inference runs with Hugging Face/Transformers offline mode and never calls a package manager.

Copy the section in `tts.toml.example` into `~/.config/radio-drama/tts.toml`, then select `tts="zonos3"` in your script. This requires an NVIDIA CUDA-capable GPU, CDI support, and sufficient free memory. The example is not installed automatically.

Embedding-based voice conditioning is the default. Set the per-request `raw` engine parameter to select raw-reference conditioning. Boolean parameters are presence flags: even `raw=false` selects raw mode. Remove the parameter to return to embeddings. These are independent generations, not multi-speaker joint generation.

## Performance controls

A leading bracket or parenthesis contains signed doses:

```text
[arousal=2, emotions.angry=3] You knew all along!
This keeps the same controls for this speaker.
(valence=1 tempo=-0.5) Let's slow down.
[] Back to unsteered delivery.
```

Each prefix **replaces the entire mapping** for that speaker, rather than adding to it. Controls persist only within one script request, never across scripts, including scripts submitted together. Other speakers retain their own mappings. `[]` (or `()`) clears the mapping; a controls-only line updates state without speaking. Mid-line brackets/parentheses are ordinary text.

Bare `valence`, `arousal`, `dominance`, `loudness`, `tempo`, `clarity`, and `articulation` expand to `mood.*`. Other controls must be qualified, such as `emotions.happy=2` or `delivery.whisper=1`. Separate entries with commas, semicolons, or whitespace; use `=` or `:` between name and dose. Doses must be finite numbers. Upstream validates control names and supported ranges. Zero is no steering on an axis, not neutral delivery; negative doses steer in the opposite direction.

## Concurrency and tuning

`ZONOS3_CONCURRENCY` defaults to 2 and bounds simultaneous HTTP generations; it also sets the native server's running-request and CUDA-graph batch limits. Set it to 1 for lower memory use, or increase it if your GPU has headroom. Speaker controls are resolved in authored order before concurrent dispatch, and output/timing is reassembled in authored order. Upstream's scheduler dynamically batches concurrent requests; no invented bulk HTTP endpoint is used.

`ZONOS3_MEMORY_RATIO` maps directly to upstream `--memory-ratio` (default 0.5), its native KV-cache allocation setting. Choose this together with concurrency for your machine; model, codec and encoder need memory too. `ZONOS3_LANGUAGE` defaults to `en_us`. `ZONOS3_ATTENTION_BACKEND` defaults to upstream `auto`, which selects a GPU-compatible backend (FlashInfer on Blackwell); override only with an upstream-supported backend. Startup/request timeout settings are shown in the example.

On RTX Blackwell (SM120), the image patches the pinned server to run FlashInfer's native FA2 kernels with zero-padded 64-lane attention heads. The model's original 32-lane softmax scale and output shape are preserved. KV storage is padded once, and upstream memory budgeting accounts for the larger pages, so the same memory budget holds fewer tokens. Both decode and prefill CUDA graphs remain enabled, including batched prefills; there is no PyTorch attention fallback. The upstream Hopper-only `fa` backend must not be forced on this hardware.

Run `just check-attention` for a numerical GPU regression check. It compares native paged prefill/decode and captured dynamic-page updates against unpadded FP32 attention for two unequal request lengths; no models are loaded and networking stays disabled.

## Upstream/API provenance

Pinned source: [`77a3bafdeb2eb2b99d1c15d2bf3339b6062bfc74`](https://github.com/Zyphra/ZONOS3-Mini/tree/77a3bafdeb2eb2b99d1c15d2bf3339b6062bfc74). Verified against `servers/sgl/scripts/serve.sh`, `scripts/env.sh`, `server/args.py`, the scheduler, `model/src/zonos3/server/schemas.py`, codec/speaker registries, and [API documentation](https://github.com/Zyphra/ZONOS3-Mini/blob/77a3bafdeb2eb2b99d1c15d2bf3339b6062bfc74/docs/api.md). Uses the base `hf://Zyphra/ZONOS3-Mini/lm/zonos3_mini` checkpoint, its matching codec/speaker encoder, the default studio steering bundle, and release pause-token rows. The private HTTP server is not published outside the container. Model downloads follow the publisher's current release repository, so keep the cache when reproducibility matters.
