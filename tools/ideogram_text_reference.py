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
    Qwen3VLTextDecoderLayer, Qwen3VLTextRotaryEmbedding, apply_rotary_pos_emb,
    eager_attention_forward,
)
from transformers.integrations.sdpa_attention import sdpa_attention_forward


def metrics(actual, expected):
    actual, expected = actual.float().cpu(), expected.float().cpu().reshape(actual.shape)
    delta = actual - expected
    index = int(delta.abs().argmax())
    return dict(relative_l2=float(delta.norm() / expected.norm().clamp_min(1e-30)),
                max_abs=float(delta.abs().max()), equal_fraction=float((delta == 0).float().mean()),
                worst_row=index // actual.shape[-1], worst_channel=index % actual.shape[-1])


def compare_operations(layer, index, native, rope, mask, attention):
    """Use each operation's native input to separate local error from propagated error."""
    values = {key.split(".", 1)[1]: tensor.to("cuda", torch.bfloat16)[None]
              for key, tensor in native.items() if key.startswith(f"layer_{index}.")}
    a = layer.self_attn
    rows = values["input"].shape[1]
    def heads(x, count):
        return x.reshape(1, rows, count, 128).transpose(1, 2)
    rotated = apply_rotary_pos_emb(heads(values["q_norm"], 32), heads(values["k_norm"], 8), *rope)
    attention_fn = sdpa_attention_forward if attention == "sdpa" else eager_attention_forward
    attended = attention_fn(a, heads(values["q_rope"], 32), heads(values["k_rope"], 8),
                            heads(values["v_proj"], 8), mask, scaling=a.scaling)[0]
    expected = {
        "input_norm": layer.input_layernorm(values["input"]),
        "q_proj": a.q_proj(values["input_norm"]),
        "k_proj": a.k_proj(values["input_norm"]),
        "v_proj": a.v_proj(values["input_norm"]),
        "q_norm": a.q_norm(values["q_proj"].reshape(1, rows, 32, 128)),
        "k_norm": a.k_norm(values["k_proj"].reshape(1, rows, 8, 128)),
        "q_rope": rotated[0].transpose(1, 2),
        "k_rope": rotated[1].transpose(1, 2),
        "attention": attended,
        "o_proj": a.o_proj(values["attention"]),
        "attention_residual": values["input"] + values["o_proj"],
        "post_norm": layer.post_attention_layernorm(values["attention_residual"]),
        "gate": layer.mlp.gate_proj(values["post_norm"]),
        "up": layer.mlp.up_proj(values["post_norm"]),
        "activated": torch.nn.functional.silu(values["gate"]) * values["up"],
        "down": layer.mlp.down_proj(values["activated"]),
        "output": values["attention_residual"] + values["down"],
    }
    result = {name: metrics(values[name][0], value) for name, value in expected.items()}
    # Also compare the complete block with identical entry activations.
    output = layer(values["input"], position_embeddings=rope, attention_mask=mask)
    result["whole_block"] = metrics(values["output"][0], output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--prompt", required=True, type=Path)
    parser.add_argument("--tokenizer", type=Path, default=Path("ref/text_encoder/tokenizer.json"))
    parser.add_argument("--work", type=Path, default=Path("build/ideogram-text-reference"))
    parser.add_argument("--attention", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--trace", action="store_true", help="Compare operations at layers 0,3,4,5,6,35 using identical inputs")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    native_path = args.work / "native.safetensors"
    subprocess.run([str(args.probe.resolve()), "text-trace" if args.trace else "text-edit", str(args.model.resolve()),
                    str(args.prompt.resolve()), str(native_path)], check=True)
    prompt = args.prompt.read_text(encoding="utf-8")
    tokens = Tokenizer.from_file(str(args.tokenizer)).encode(
        "<|im_start|>user\n" + prompt + "<|im_end|>\n", add_special_tokens=False).ids
    native = load_file(native_path)
    assert tokens == native["token_ids"].int().tolist(), "tokenization differs"
    actual = native["prompt_embedding"]
    taps = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)
    report = dict(model=str(args.model.resolve()), prompt=prompt, attention=args.attention,
                  tokens=len(tokens), tokens_match=True, layers=[], operations={})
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
            if args.trace and f"layer_{i}.input" in native:
                ops = compare_operations(layer, i, native, rope, mask, args.attention)
                report["operations"][str(i)] = ops
                print(f"layer {i} isolated: " + ", ".join(
                    f"{name}={value['relative_l2']:.6%}" for name, value in ops.items()), flush=True)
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
