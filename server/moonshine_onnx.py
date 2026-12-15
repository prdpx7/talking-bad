"""Moonshine speech-to-text on CPU with onnxruntime (no PyTorch). Models from voice/speech/export_moonshine.py.

  stt = Moonshine("models/moon-base", int8=True); stt(audio_float32_16k) -> text
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

BOS, EOS = 1, 2


class Moonshine:
    def __init__(self, folder: str, int8: bool = True, threads: int = 4):
        d = Path(folder)
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        suffix = ".int8.onnx" if int8 and (d / "encoder.int8.onnx").exists() else ".onnx"
        self.enc = ort.InferenceSession(str(d / f"encoder{suffix}"), o, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(d / f"decoder{suffix}"), o, providers=["CPUExecutionProvider"])
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))

    def __call__(self, audio: np.ndarray) -> str:
        audio = np.asarray(audio, dtype=np.float32)[None, :]
        if audio.shape[1] < 1600:  # under 0.1 s: nothing to hear
            return ""
        hidden = self.enc.run(None, {"audio": audio})[0]
        tokens = [BOS]
        limit = int(audio.shape[1] / 16000 * 8) + 10  # about 6 tokens per second of speech, with room
        for _ in range(limit):
            logits = self.dec.run(None, {"tokens": np.array([tokens], dtype=np.int64), "hidden": hidden})[0]
            t = int(logits[0].argmax())
            if t == EOS:
                break
            tokens.append(t)
            if len(tokens) > 8 and len(set(tokens[-6:])) == 1:  # stuck on one token
                break
        return self.tok.decode(tokens[1:], skip_special_tokens=True).strip()
