"""Small ComfyUI output bridge. No model or decoder fork."""
import importlib.util
import json
from pathlib import Path
import re
import sys

import soundfile as sf
import torch

# ComfyUI loads custom node packages under generated module names. Find the actual
# loaded package rather than loading a second copy of its model classes.
def upstream():
    for module in list(sys.modules.values()):
        if getattr(module, "__file__", None) == "/opt/ComfyUI/custom_nodes/ComfyUI-Drama3/nodes.py":
            return module
    raise RuntimeError("ComfyUI-Drama3 nodes were not loaded")


class Reference:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"path": ("STRING",)}}
    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "load"
    CATEGORY = "audio/drama3"

    def load(self, path):
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        return ({"waveform": torch.from_numpy(samples.T.copy())[None], "sample_rate": rate},)

    @classmethod
    def IS_CHANGED(cls, path):
        import hashlib
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native_spans(lines, expected, mode):
    """Validate ordered content; missing separators need alignment, not guesses."""
    def characters(speaker, text):
        parts = re.split(r"<\|speaker:(\d+)\|>", text)
        result = [(speaker, char) for char in re.sub(r"\s+", "", parts[0])]
        for tag, body in zip(parts[1::2], parts[2::2]):
            result.extend((int(tag), char) for char in re.sub(r"\s+", "", body))
        return result

    wanted, boundaries = [], []
    for speaker, text in expected:
        wanted.extend(characters(speaker, text))
        boundaries.append(len(wanted))
    actual, edges = [], {0: 0}
    previous_end = 0
    for piece in lines:
        if piece["start"] != previous_end or piece["end"] <= piece["start"]:
            raise RuntimeError("Drama3 missing/misordered audio frame boundaries")
        fragment = characters(piece["speaker"], piece["text"])
        if not fragment:
            raise RuntimeError("Drama3 returned an empty text chunk")
        actual.extend(fragment)
        edges[len(actual)] = piece["end"]
        previous_end = piece["end"]
    if actual != wanted:
        raise RuntimeError("Drama3 missing/misordered content; retry the take")
    if any(boundary not in edges for boundary in boundaries):
        if mode == "one take per speaker":
            raise RuntimeError("Drama3 missing separators prevent reliable single-mode scene ordering")
        return None
    spans, start = [], 0
    for boundary in boundaries:
        end = edges[boundary]
        spans.append([start * 2048 / 44100, end * 2048 / 44100])
        start = end
    return spans


class Export:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"codec": ("DRAMA3_CODEC",), "codes": ("DRAMA3_CODES",),
                             "path": ("STRING",), "expected": ("STRING",), "mode": ("STRING",)}}
    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "audio/drama3"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def save(self, codec, codes, path, expected, mode):
        spans = native_spans(codes["lines"], json.loads(expected), mode)
        if spans is None:
            import logging
            logging.warning("Drama3 ordered audio lacks native line separators; using shared forced alignment")
        if not codes["lines"] or codes["lines"][-1]["end"] != codes["codes"].shape[-1]:
            raise RuntimeError("Drama3 line/code frame mismatch")
        # Stock Drama3Decode inserts 300 ms per take and trims >750 ms pauses.
        # decode(gap=0) decodes each native take independently without either
        # transformation, so all boundaries remain 2048 samples per codec frame.
        waveform = upstream().decode(codec, codes, gap=0.0)
        wanted = codes["codes"].shape[-1] * 2048
        if waveform.shape[-1] != wanted:
            raise RuntimeError(f"Decoder sample/frame mismatch: {waveform.shape[-1]} != {wanted}")
        sf.write(path, waveform.T.numpy(), 44100, subtype="PCM_16")
        Path(path).with_suffix(".json").write_text(json.dumps({} if spans is None else {"spans": spans}))
        return {"ui": {"radio_drama_wav": [path]}}


NODE_CLASS_MAPPINGS = {"RadioDrama3Reference": Reference, "RadioDrama3Export": Export}
