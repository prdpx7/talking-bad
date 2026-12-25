"""Exports a Moonshine model (base, tiny or a fine-tune) to two ONNX files for CPU devices.

  encoder.onnx  audio [1, samples] float32 16 kHz -> hidden [1, frames, dim]
  decoder.onnx  tokens [1, n] int64, hidden -> logits of the last token [1, vocab]
plus tokenizer.json. The decoder has no KV cache: voice commands are under ~30 tokens, so re-running
the short sequence is simpler and still fast. Run it with server/moonshine_onnx.py.

Run (teacher environment):
  cd train && uv run stt/export_moonshine.py --model moon-base
Output: data/speech/onnx/<model>/
"""

import argparse
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]


def strip_metadata(path):
    """Remove doc strings and node metadata from an ONNX file in place, keeping its external weights.

    The dynamo exporter stores a Python stack trace on every node, with the absolute paths of the
    export script and the installed packages. They are not needed to run the model."""
    import onnx
    model = onnx.load(str(path), load_external_data=False)

    def clean(graph):
        graph.doc_string = ""
        for node in graph.node:
            node.doc_string = ""
            del node.metadata_props[:]
            for attr in node.attribute:
                if attr.HasField("g"):
                    clean(attr.g)
                for g in attr.graphs:
                    clean(g)
        for v in list(graph.input) + list(graph.output) + list(graph.value_info):
            v.doc_string = ""
            del v.metadata_props[:]
        del graph.metadata_props[:]

    clean(model.graph)
    for f in model.functions:
        f.doc_string = ""
        del f.metadata_props[:]
        for node in f.node:
            node.doc_string = ""
            del node.metadata_props[:]
    model.doc_string = ""
    del model.metadata_props[:]
    onnx.save(model, str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="fine-tune name in data/speech/models or a model id")
    ap.add_argument("--int8", action="store_true", help="also write dynamic int8 copies (smaller, faster on CPU)")
    args = ap.parse_args()
    from transformers import AutoProcessor, MoonshineForConditionalGeneration
    folder = REPO / "data" / "speech" / "models" / args.model
    path = str(folder) if folder.exists() else args.model
    model = MoonshineForConditionalGeneration.from_pretrained(path, attn_implementation="eager").eval()
    proc = AutoProcessor.from_pretrained(path)
    out = REPO / "data" / "speech" / "onnx" / Path(args.model).name
    out.mkdir(parents=True, exist_ok=True)

    class Enc(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model.model.encoder

        def forward(self, audio):
            # The encoder's own forward, without the attention mask: transformers 5.2 crashes when no mask is
            # given, and a mask bakes the audio length into the exported graph. One clip needs no mask.
            m = self.m
            x = torch.nn.functional.tanh(m.conv1(audio.unsqueeze(1)))
            x = m.groupnorm(x)
            x = torch.nn.functional.gelu(m.conv2(x))
            x = torch.nn.functional.gelu(m.conv3(x)).permute(0, 2, 1)
            pos = torch.arange(0, x.shape[1], device=x.device).unsqueeze(0)
            emb = m.rotary_emb(x, position_ids=pos)
            for layer in m.layers:
                x = layer(x, attention_mask=None, position_ids=pos, position_embeddings=emb)
            return m.layer_norm(x)

    class Dec(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model.model.decoder
            self.head = model.proj_out

        def forward(self, tokens, hidden):
            h = self.m(input_ids=tokens, encoder_hidden_states=hidden, use_cache=False).last_hidden_state
            return self.head(h[:, -1])

    audio = torch.randn(1, 16000 * 2)
    with torch.no_grad():
        hidden = Enc()(audio)
        tokens = torch.tensor([[1, 100, 200]])
        torch.onnx.export(Enc(), (audio,), out / "encoder.onnx", input_names=["audio"], output_names=["hidden"],
                          dynamic_axes={"audio": {1: "samples"}, "hidden": {1: "frames"}}, opset_version=17, dynamo=True)
        torch.onnx.export(Dec(), (tokens, hidden), out / "decoder.onnx", input_names=["tokens", "hidden"],
                          output_names=["logits"], dynamic_axes={"tokens": {1: "n"}, "hidden": {1: "frames"}},
                          opset_version=17, dynamo=True)
        ref = Dec()(tokens, hidden)
    for name in ("encoder", "decoder"):
        strip_metadata(out / f"{name}.onnx")
    proc.tokenizer.save_pretrained(out)
    import onnxruntime as ort
    e = ort.InferenceSession(str(out / "encoder.onnx")).run(None, {"audio": audio.numpy()})[0]
    d = ort.InferenceSession(str(out / "decoder.onnx")).run(None, {"tokens": tokens.numpy(), "hidden": e})[0]
    print("max diff vs torch:", float(abs(d - ref.numpy()).max()))
    a2 = torch.randn(1, 16000 * 5 + 123)
    e2 = ort.InferenceSession(str(out / "encoder.onnx")).run(None, {"audio": a2.numpy()})[0]
    with torch.no_grad():
        ref2 = Enc()(a2)
        hf = model.model.encoder(a2, attention_mask=torch.ones_like(a2, dtype=torch.long)).last_hidden_state
    print("other length ok:", e2.shape, "diff", float(abs(e2 - ref2.numpy()).max()), "vs HF", float((ref2 - hf).abs().max()))
    if args.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        for name in ("encoder", "decoder"):
            quantize_dynamic(out / f"{name}.onnx", out / f"{name}.int8.onnx", weight_type=QuantType.QInt8)
    print("wrote", out)


if __name__ == "__main__":
    main()
