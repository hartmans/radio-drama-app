"""Explicit online phase: fetch release inference artifacts into the shared HF cache."""
from huggingface_hub import snapshot_download

# Includes both decoders, the raw-reference codec, ownmect encoder, LM text rows,
# and release registries. Steering directions are baked in from upstream Git.
# Excludes GGUF/MLX/other optional language-model exports.
path = snapshot_download('Zyphra/ZONOS3-Mini', allow_patterns=[
    'lm/zonos3_mini/**', 'autoencoder/**', 'speaker_encoders/ownmect_s2/**',
    'registries/**', 'LICENSE*', 'README*',
])
print(path)
