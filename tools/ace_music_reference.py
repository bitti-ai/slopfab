"""Compare ACE CUDA stages with full-sequence PyTorch and the upstream decoder.

Development only. Requires torch, safetensors, and a local ACE-Music-V1-Flash checkout.
"""
import argparse
import importlib.util
from pathlib import Path
import subprocess

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F
from moss_reference import Weights


def transformer(w, mode, fixture):
    lm = mode == "lm"
    dit = mode == "dit"
    prefix = {"lm": "text_encoders.lm.", "dit": "model.diffusion_model.",
              "lyrics": "text_encoders.lyrics_encoder."}[mode]
    if lm:
        table = w.get(prefix + "embed_tokens.weight")
        x = table[fixture["tokens"].long()]
    else:
        x = fixture["hidden"].cuda().bfloat16()
    n = len(x)
    phase = torch.arange(n, device="cuda")[:, None] / 1e7 ** (torch.arange(32, device="cuda") / 32)
    cos, sin = phase.cos().bfloat16()[:, None], phase.sin().bfloat16()[:, None]

    def rope(t):
        a, b = t[..., :32], t[..., 32:64]
        return torch.cat((a*cos - b*sin, b*cos + a*sin, t[..., 64:]), -1)

    visits = list(range(16)) + list(range(8 if lm else 16, 24))
    for index, layer in enumerate(visits):
        if lm and index in (8, 16):
            if index == 8:
                write = w.linear(x, prefix + "projection") * w.get(prefix + "scale")
                x = w.get(prefix + "initial_state.weight")[:n]
            value = (x * w.get(prefix + "decay")).float()
            anchor = write.float()
            factor = (value * anchor).sum(-1, True) / (anchor.square().sum(-1, True) + 1e-6)
            x = write + (value - factor * anchor).bfloat16()

        p = f"{prefix}layers.{layer}."
        y = w.norm(x, p + "input_layernorm.weight", True)
        if layer % 4 == 3:
            a = p + "self_attn."
            q, gate = w.linear(y, a + "q_proj").view(n, 8, 512).chunk(2, -1)
            q = rope(w.norm(q, a + "q_norm.weight", True))
            k = rope(w.norm(w.linear(y, a + "k_proj").view(n, 2, 256), a + "k_norm.weight", True))
            v = w.linear(y, a + "v_proj").view(n, 2, 256)
            h = F.scaled_dot_product_attention(q.transpose(0, 1),
                k.transpose(0, 1).repeat_interleave(4, 0), v.transpose(0, 1).repeat_interleave(4, 0),
                is_causal=not dit)
            update = w.linear((h.transpose(0, 1) * gate.sigmoid()).reshape(n, -1), a + "o_proj")
        else:
            a = p + "linear_attn."
            reverse = dit and layer % 2
            if reverse:
                y = y.flip(0)
            proj = w.linear(y, a + "in_proj_qkv")
            qkv = F.conv1d(proj.float().T, w.get(a + "conv1d.weight").float(), padding=3, groups=6144)
            q, k, v = F.silu(qkv[:, :n].T).bfloat16().reshape(n, 3, 16, 128).unbind(1)
            beta = w.linear(y, a + "in_proj_b").sigmoid().float()
            dt = F.softplus(w.linear(y, a + "in_proj_a").float() + w.get(a + "dt_bias"))
            decay = (-w.get(a + "A_log").float().exp() * dt).exp()
            state = torch.zeros(16, 128, 128, device="cuda")
            outputs = []
            for i in range(n):
                key = F.normalize(k[i].float(), dim=-1)[..., None]
                query = F.normalize(q[i].float(), dim=-1)[..., None]
                state *= decay[i, :, None, None]
                change = (v[i] - (state * key).sum(1)) * beta[i, :, None]
                state += key * change[:, None, :]
                outputs.append((state * query).sum(1) / 128**.5)
            z = w.linear(y, a + "in_proj_z").reshape(n, 16, 128)
            h = w.norm(torch.stack(outputs).bfloat16(), a + "norm.weight") * F.silu(z.float())
            update = w.linear(h.bfloat16().flatten(1), a + "out_proj")
            if reverse:
                update, q = update.flip(0), q.flip(0)

        if dit and layer >= 18:
            def bank(key):
                return w.get(p + key).reshape(16, *q.shape[1:]).transpose(0, 1)
            h = F.scaled_dot_product_attention(q[3:].transpose(0, 1), bank("refiner_key"),
                                               bank("refiner_value"))
            update[3:] += h.transpose(0, 1).flatten(1) * w.get(p + "refiner_scale")
        x += update
        y = w.norm(x, p + "post_attention_layernorm.weight", True)
        h = F.silu(w.linear(y, p + "mlp.gate_proj")) * w.linear(y, p + "mlp.up_proj")
        x += w.linear(h, p + "mlp.down_proj")
    if dit:
        return w.norm(x[3:], prefix + "final_norm.weight", True)
    y = w.norm(x, prefix + "norm.weight", True)
    return F.linear(y[-1], table) if lm else y


def decoder(w, fixture, source):
    # The bundle already folds weight normalization and stores Snake factors.
    spec = importlib.util.spec_from_file_location("ace_decoder", source)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    with torch.device("meta"):
        model = upstream.SpecDecoder(C0=128)

    class FoldedSnake(nn.Module):
        def __init__(self, path, shape):
            super().__init__()
            self.alpha = w.get(path + ".alpha").view(shape)
            self.inv = w.get(path + ".inverse_beta").view(shape)

        def forward(self, x):
            return x + (x * self.alpha).sin().square() * self.inv

    for name, module in list(model.named_modules()):
        path = "vae." + name
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            nn.utils.parametrize.remove_parametrizations(module, "weight")
            module.weight = nn.Parameter(w.get(path + ".weight"))
            module.bias = nn.Parameter(w.get(path + ".bias"))
        elif isinstance(module, (upstream.SnakeBeta1d, upstream.SnakeBeta2d)):
            shape = (1, -1, 1) if isinstance(module, upstream.SnakeBeta1d) else (1, 1, 1, -1)
            model.set_submodule(name, FoldedSnake(path, shape))
    latent = fixture["audio_latents"].cuda()
    real, imag = torch.cat(model(latent.T[None]), 0).unbind(1)
    spectrum = F.pad(torch.complex(real, imag).transpose(1, 2), (0, 0, 0, 1))
    # A real inverse FFT requires real DC and Nyquist values. cuFFT can
    # interpret an imaginary DC component as a nonzero Nyquist coefficient.
    spectrum[:, 0].imag.zero_()
    window = torch.hann_window(4096, device="cuda")
    return upstream.istft_center_true(spectrum, 4096, 480, 4096, window, len(latent) * 1920).T


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--source", type=Path, required=True, help="ACE-Music-V1-Flash repository")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(515)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    for mode, fixture in (
        ("lm", {"tokens": torch.tensor([248045, 8948, 198, 14, 1111, 248046, 198, 248045, 248068], dtype=torch.float32)}),
        ("lyrics", {"hidden": torch.randn(19, 1024) * .03}),
        ("dit", {"hidden": torch.randn(37, 2048) * .3}),
        ("vae", {"audio_latents": torch.randn(9, 128) * .4}),
    ):
        src, dst = args.out / (mode + "-in.safetensors"), args.out / (mode + "-out.safetensors")
        save_file(fixture, str(src))
        subprocess.run([args.probe, "ace-" + mode, args.model, str(src), str(dst)], check=True)
        actual = load_file(str(dst))["output"]
        w = Weights(args.model)
        if mode == "vae":
            ref = decoder(w, fixture, args.source / "acemusic/backend/pytorch/audio_decoder_model.py")
        else:
            ref = transformer(w, mode, fixture)
        expected = ref.cpu().float()
        del w, ref
        assert actual.shape == expected.shape
        relative = (expected - actual).norm() / expected.norm()
        cosine = F.cosine_similarity(expected.flatten(), actual.flatten(), dim=0)
        print(mode, "relative RMS", relative.item(), "cosine", cosine.item(), flush=True)
        assert relative < (.0001 if mode == "vae" else .05)


if __name__ == "__main__":
    main()
