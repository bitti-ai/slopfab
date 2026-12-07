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
                worst_row=index // actual.shape[-1], worst_channel=index % actual.shape[-1],
                first_token_error_fraction=float(delta[0].square().sum() / delta.square().sum().clamp_min(1e-30)))


def capture_reference(layer, x, rope, mask, positions):
    values = {"input": x[0].float().cpu()}
    handles = []
    def save(name, value):
        values[name] = value.reshape(x.shape[1], -1).float().cpu().contiguous()
    modules = {"input_norm": layer.input_layernorm, "q_proj": layer.self_attn.q_proj,
               "k_proj": layer.self_attn.k_proj, "v_proj": layer.self_attn.v_proj,
               "q_norm": layer.self_attn.q_norm, "k_norm": layer.self_attn.k_norm,
               "o_proj": layer.self_attn.o_proj, "post_norm": layer.post_attention_layernorm,
               "gate": layer.mlp.gate_proj, "up": layer.mlp.up_proj, "down": layer.mlp.down_proj}
    for name, module in modules.items():
        handles.append(module.register_forward_hook(lambda m, args, out, name=name: save(name, out)))
    for name, module in (("attention", layer.self_attn.o_proj),
                         ("attention_residual", layer.post_attention_layernorm),
                         ("activated", layer.mlp.down_proj)):
        handles.append(module.register_forward_pre_hook(lambda m, args, name=name: save(name, args[0])))
    try:
        out = layer(x, position_embeddings=rope, attention_mask=mask, position_ids=positions)
    finally:
        for handle in handles:
            handle.remove()
    q, k = (values[name].to(x.device, x.dtype).reshape(1, x.shape[1], heads, 128).transpose(1, 2)
            for name, heads in (("q_norm", 32), ("k_norm", 8)))
    q, k = apply_rotary_pos_emb(q, k, *rope)
    save("q_rope", q.transpose(1, 2))
    save("k_rope", k.transpose(1, 2))
    save("output", out)
    return out, values


def compare_operations(layer, index, native, rope, mask, attention, fp32_projections=False):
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
    if fp32_projections:
        # Float32 products of the SAME BF16 inputs and weights distinguish
        # partial-reduction rounding from quantization of model parameters.
        allow_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for name, source, module in (
                ("q_proj", "input_norm", a.q_proj), ("k_proj", "input_norm", a.k_proj),
                ("v_proj", "input_norm", a.v_proj), ("o_proj", "attention", a.o_proj),
                ("gate", "post_norm", layer.mlp.gate_proj), ("up", "post_norm", layer.mlp.up_proj),
                ("down", "activated", layer.mlp.down_proj),
            ):
                accurate = torch.nn.functional.linear(values[source].float(), module.weight.float(),
                    module.bias.float() if module.bias is not None else None).to(torch.bfloat16)
                result[name]["native_vs_fp32"] = metrics(values[name][0], accurate)
                result[name]["reference_vs_fp32"] = metrics(expected[name][0], accurate)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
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
    parser.add_argument("--precise-gemm", action="store_true", help="Disable BF16 partial-reduction rounding in PyTorch too")
    parser.add_argument("--fp32-projections", action="store_true", help="With --trace, compare each projection to FP32 accumulation")
    args = parser.parse_args()
    if args.fp32_projections and not args.trace:
        parser.error("--fp32-projections requires --trace")
    args.work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.precise_gemm:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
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
                  tokens=len(tokens), tokens_match=True, layers=[], operations={},
                  propagated_operations={},
                  bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    reference_trace = {}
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
                ops = compare_operations(layer, i, native, rope, mask, args.attention, args.fp32_projections)
                report["operations"][str(i)] = ops
                print(f"layer {i} isolated: " + ", ".join(
                    f"{name}={value['relative_l2']:.6%}" for name, value in ops.items()), flush=True)
                x, values = capture_reference(layer, x, rope, mask, positions)
                report["propagated_operations"][str(i)] = {
                    name: metrics(native[f"layer_{i}.{name}"], value) for name, value in values.items()}
                reference_trace.update({f"layer_{i}.{name}": value for name, value in values.items()})
            else:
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
        if reference_trace:
            save_file(reference_trace, args.work / "reference-trace.safetensors")
    (args.work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"all captured features: {report['relative_l2']:.6%}", flush=True)


if __name__ == "__main__":
    main()
