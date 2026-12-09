# VoxCPM2 engine

Em dashes (`—`) pass through unchanged in dialogue and reference/continuation
transcripts. Other typographic punctuation still uses the shared normalization.
Rebuild the image to apply this change.

Build with `just build` and populate the model cache with `just download` from
`tts_engines/voxcpm2`. The download target is the explicit online phase and uses
`/srv/ai/models/voxcpm2` by default; set `VOXCPM_HF_CACHE` to match a different
host model-cache mount. Inference runs with the proxy's default network mode
`none`.

Set `VOXCPM_INFERENCE_TIMESTEPS` (default `20`) and `VOXCPM_CFG_VALUE` (default
`2.0`) in the engine environment to control sampling steps and guidance strength.

The engine renders lines serially.  It always supplies the original speaker
sample as VoxCPM2's `reference_wav_path`, preserving the speaker's identity.

For a line that begins with a non-empty parenthetical, such as
`(flustered, quiet)I understand.`, the parenthetical is a VoxCPM2 control
instruction.  The line uses reference-only cloning: it does not supply a
prompt WAV or prompt text, because VoxCPM2's continuation/ultimate-cloning
mode does not support style controls.

For every other line, the engine uses continuation cloning.  The first such
line for a speaker is prompted with that speaker's original reference WAV and
its reference transcript. A controlled line becomes the continuation prompt
for later un-controlled lines from that speaker; its parenthetical control is
excluded from the stored prompt text. The engine keeps that prompt fixed rather
than chaining each generated line into the next, avoiding progressive voice
degradation.

Prompt state is scoped to one render request, so concurrently submitted script
requests do not condition one another.

The engine also advertises `streaming` and serves a single render request over
a Unix socket, using the same resident model and cloning rules as batch renders.
Model access is exclusive: a stream can start between background batch lines,
then holds the model until it ends. Client disconnect stops generation after
the current generator advance finishes. Engine failures are logged and close
the socket with whatever audio was already produced.

Rebuild the VoxCPM2 image to enable streaming. Existing non-streaming container
images continue to work with the host's batch protocol and streaming fallback.
