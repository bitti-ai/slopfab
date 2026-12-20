"""Development-only PyTorch reference for a single square ImageSR x4 tile.

Requires a CUDA PyTorch build, diffusers, pillow and safetensors. Use the
Diffusers FLUX.1 VAE from Kandinsky's release. Matches slopfab's BF16 GEMM
path with ConvRot on activations and FP32 row scales on the INT8 weights.
"""
import argparse

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL
from safetensors.torch import load_file, save_file


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    vae = AutoencoderKL(
        in_channels=3, out_channels=3, latent_channels=16,
        block_out_channels=(128, 256, 512, 512),
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        layers_per_block=2, use_quant_conv=False, use_post_quant_conv=False,
    )
    vae.load_state_dict(load_file(args.vae))
    vae.eval().cuda()
    pixels = torch.from_numpy(np.array(Image.open(args.input).convert("RGB")))
    pixels = pixels.permute(2, 0, 1).unsqueeze(0).cuda().float() / 255
    assert pixels.shape[2] == pixels.shape[3] and pixels.shape[2] % 4 == 0
    hr = F.interpolate(pixels, scale_factor=4, mode="bicubic", align_corners=False)
    latent = vae.encode(hr.clamp(0, 1) * 2 - 1).latent_dist.mode() * 0.3611
    grid = latent.shape[2] // 2

    weights = load_file(args.model, device="cuda:0")
    bf = torch.bfloat16
    rotation = torch.ones((1, 1), device="cuda")
    base = torch.ones((4, 4), device="cuda") - 2 * torch.eye(4, device="cuda").flip(0)
    for _ in range(4):
        rotation = torch.kron(rotation, base / 2)

    def linear(x, key):
        w = weights[key + ".weight"]
        if w.dtype == torch.int8:
            w = (w.float() * weights[key + ".weight_scale"]).to(bf)
            x = (x.reshape(-1, 256).float() @ rotation).reshape_as(x).to(bf)
        return F.linear(x, w, weights.get(key + ".bias"))

    def adaln(x, shift, scale):
        return (F.layer_norm(x.float(), (2560,)) * (1 + scale) + shift).to(bf)

    coords = torch.arange(grid, device="cuda")
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    freq = 10000 ** (-torch.arange(24, device="cuda").float() / 24)
    angles = torch.cat([torch.zeros(grid * grid, 16, device="cuda"),
                        y.reshape(-1, 1) * freq, x.reshape(-1, 1) * freq], -1)
    rope = torch.polar(torch.ones_like(angles), angles)[:, None]

    def norm_rope(t, key):
        t = F.rms_norm(t.float(), (128,), weights[key].float()).to(bf)
        pairs = torch.view_as_complex(t.float().reshape(*t.shape[:-1], 64, 2))
        return torch.view_as_real(pairs * rope).flatten(-2).to(bf)

    tokens = latent.reshape(16, grid, 2, grid, 2).permute(1, 3, 2, 4, 0).reshape(-1, 64)
    h = linear(tokens.to(bf), "visual_embeddings.in_layer")
    for i in range(50):
        p = f"visual_transformer_blocks.{i}."
        a = p + "self_attention."
        sa, sc, ga, sf, fc, gf = weights[p + "modulation_table"][19]
        qkv = linear(adaln(h, sa, sc), a + "to_qkv").view(-1, 3, 20, 128)
        q, k, v = qkv.unbind(1)
        q = norm_rope(q, a + "query_norm.weight")
        k = norm_rope(k, a + "key_norm.weight")
        attn = F.scaled_dot_product_attention(*(t.transpose(0, 1)[None] for t in (q, k, v)))
        attn = attn[0].transpose(0, 1).reshape(-1, 2560)
        h = (h.float() + ga * linear(attn, a + "out_layer")).to(bf)
        h = (h.float() + weights[p + "xattn_bias_table"][19]).to(bf)
        ff = F.gelu(linear(adaln(h, sf, fc), p + "feed_forward.in_layer"))
        h = (h.float() + gf * linear(ff, p + "feed_forward.out_layer")).to(bf)
    h = adaln(h, *weights["out_layer.modulation_table"][19])
    pred = linear(h, "out_layer.out_layer").view(grid, grid, 16, 2, 2)
    pred = pred.permute(2, 0, 3, 1, 4).reshape_as(latent)
    decoded = vae.decode((latent - 0.244 * pred.float()) / 0.3611).sample
    output = (decoded * .5 + .5).clamp(0, 1)
    save_file({"input": pixels.transpose(0, 1).cpu().contiguous(),
               "pixels": output.transpose(0, 1).cpu().contiguous()}, args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "vae", "input", "out"):
        parser.add_argument("--" + key, required=True)
    run(parser.parse_args())
