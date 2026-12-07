"""Compare native edit conditioning to Transformers' Qwen3-VL decoder layers.

Uses local weights and tokenizer; does not download model files. Requires a
CUDA PyTorch installation and Transformers with Qwen3-VL support. Matches the
official pipeline's after-block taps and channel/layer interleaving.
"""
import argparse
import json
from pathlib import Path
import subprocess

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextDecoderLayer, Qwen3VLTextRotaryEmbedding,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--prompt", required=True, type=Path)
    parser.add_argument("--tokenizer", type=Path, default=Path("ref/text_encoder/tokenizer.json"))
    parser.add_argument("--work", type=Path, default=Path("build/ideogram-text-reference"))
    parser.add_argument("--attention", choices=("sdpa", "eager"), default="sdpa")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    native_path = args.work / "native.safetensors"
    subprocess.run([str(args.probe.resolve()), "text-edit", str(args.model.resolve()),
                    str(args.prompt.resolve()), str(native_path)], check=True)
    prompt = args.prompt.read_text(encoding="utf-8")
    tokens = Tokenizer.from_file(str(args.tokenizer)).encode(
        "<|im_start|>user\n" + prompt + "<|im_end|>\n", add_special_tokens=False).ids
    native = load_file(native_path)
    assert tokens == native["token_ids"].int().tolist(), "tokenization differs"
    actual = native["prompt_embedding"]
    taps = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)
    report = dict(model=str(args.model.resolve()), prompt=prompt, attention=args.attention,
                  tokens=len(tokens), tokens_match=True, layers=[])
    with torch.inference_mode(), safe_open(args.model, framework="pt") as weights:
        prefix = next(k[:-len("embed_tokens.weight")] for k in weights.keys()
                      if k.endswith("embed_tokens.weight"))
        width = weights.get_tensor(prefix + "layers.0.mlp.up_proj.weight").shape[0]
        config = Qwen3VLTextConfig(
            hidden_size=4096, intermediate_size=width, num_hidden_layers=36,
            num_attention_heads=32, num_key_value_heads=8, head_dim=128,
            rope_scaling={"rope_type": "default", "mrope_section": [24, 20, 20],
                          "mrope_interleaved": True})
        config._attn_implementation = args.attention
        x = weights.get_tensor(prefix + "embed_tokens.weight")[tokens].to("cuda", torch.bfloat16)[None]
        positions = torch.arange(len(tokens), device="cuda")[None]
        rope = Qwen3VLTextRotaryEmbedding(config, device="cuda")(x, positions)
        mask = torch.triu(torch.full((len(tokens), len(tokens)), float("-inf"),
                                    device="cuda", dtype=torch.bfloat16), diagonal=1)[None, None]
        captured = []
        for i in range(36):
            with torch.device("meta"):
                layer = Qwen3VLTextDecoderLayer(config, i)
            state = {k: weights.get_tensor(prefix + f"layers.{i}." + k).to("cuda", torch.bfloat16)
                     for k in layer.state_dict()}
            layer.load_state_dict(state, assign=True)
            layer.eval()
            x = layer(x, position_embeddings=rope, attention_mask=mask, position_ids=positions)
            if i in taps:
                expected = x[0].float().cpu()
                delta = actual.reshape(len(tokens), 4096, len(taps))[:, :, len(captured)] - expected
                error = float(delta.norm() / expected.norm())
                report["layers"].append(dict(layer=i, relative_l2=error))
                captured.append(expected)
                print(f"layer {i}: {error:.6%}", flush=True)
            del layer, state
        expected = torch.stack(captured, -1).reshape(len(tokens), -1)
        report["relative_l2"] = float((actual - expected).norm() / expected.norm())
        save_file({"prompt_embedding": expected}, args.work / "expected.safetensors")
    (args.work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"all captured features: {report['relative_l2']:.6%}", flush=True)


if __name__ == "__main__":
    main()
