"""Check real packed W4A8/W6A8 transformer projections against independent PyTorch INT8 equations."""
import argparse
import json
from pathlib import Path
import subprocess

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from moss_reference import rotate


def decode_packed(st, name, state, device):
    params = state.get('params', state)
    bits = {'w6a8_int8': 6, 'asym_w4a8_int8': 4}[state['format']]
    packed = st.get_tensor(name + '.weight').to(device).view(torch.uint8)
    out, width = packed.shape
    k = width * 8 // bits
    low = packed[:, :k//2]
    codes = torch.stack((low & 15, low >> 4), -1).reshape(out, k)
    if bits == 6:
        high = packed[:, k//2:]
        high = torch.stack(tuple((high >> shift) & 3 for shift in (0, 2, 4, 6)), -1).reshape(out, k)
        values = (codes | (high << 4)).float() - 32
    else:
        book = st.get_tensor(name + '.weight_codebook').to(device)
        values = book[codes.long()]
    groups = st.get_tensor(name + '.weight_s_rel').to(device).float()
    weights = (values * groups.repeat_interleave(params['group_size'], -1)).round().clamp(-127, 127)
    return weights.to(torch.int8), st.get_tensor(name + '.weight_s_channel').to(device)


def packed_linear(x, weights, channel):
    rotated = rotate(x.reshape(-1, x.shape[-1]))
    scale = rotated.float().abs().amax(-1).div(127).clamp_min(1e-30)
    quant = (rotated / scale.bfloat16()[:, None]).round().clamp(-128, 127).to(torch.int8)
    accum = torch._int_mm(quant, weights.T.contiguous())
    return (accum.float() * scale[:, None] * channel).bfloat16().reshape(*x.shape[:-1], -1)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--probe", required=True, help="Ideogram probe for 4.6 or W4A8 probe for H3")
    args = parser.parse_args()
    directory = Path("build/w4a8-support")
    directory.mkdir(parents=True, exist_ok=True)
    with safe_open(args.model, framework="pt", device="cpu") as st:
        command = [args.probe]
        keys = set(st.keys())
        if "embed_image_indicator.weight" in keys:
            command.append("project")
            names = ("layers.1.attention.qkv", "layers.1.attention.o",
                     "layers.1.feed_forward.w1", "layers.1.feed_forward.w2",
                     "layers.1.feed_forward.w3")
        else:
            names = ("blocks.0.attn.qkv_proj", "blocks.0.attn.out_proj",
                     "blocks.0.mlp.fc1", "blocks.0.mlp.fc2")
        for name in names:
            local = name + ".comfy_quant"
            if local in keys:
                state = json.loads(bytes(st.get_tensor(local).tolist()))
            else:
                state = json.loads(st.metadata()["_quantization_metadata"])["layers"][name]
            weights, channel = decode_packed(st, name, state, "cuda")
            torch.manual_seed(24)
            x = torch.randn(32, weights.shape[1]).cuda().bfloat16()
            x[0] = 0
            x[1, 0] = 16
            expected = packed_linear(x, weights, channel).float().cpu()
            fixture = directory / (name + "-input.safetensors")
            result = directory / (name + "-output.safetensors")
            save_file({"input": x.float().cpu()}, str(fixture))
            subprocess.run([*command, args.model, name, str(fixture), str(result)], check=True)
            actual = load_file(str(result))["output"]
            error = actual - expected
            relative = float(error.square().mean().sqrt() / expected.square().mean().sqrt())
            print(name, "relative_rms", relative, "max_abs", float(error.abs().max()), flush=True)
            assert torch.isfinite(actual).all() and relative < 1e-5
            del weights, x
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
