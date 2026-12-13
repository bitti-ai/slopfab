"""Compare native Ideogram transformer with the official 4.6 PyTorch blocks.

No downloads. Reference positions come directly from the official pipeline.
Works on CPU when a CUDA PyTorch installation is unavailable.
"""
import ast
import argparse
from contextlib import nullcontext
import importlib
import json
from pathlib import Path
import subprocess
import sys
import types

import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from moss_reference import rotate
from w4a8_reference import decode_packed, packed_linear

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--probe", required=True, type=Path)
parser.add_argument("--model", required=True, type=Path)
parser.add_argument("--source", default="../Ideogram-4.6-dev-code/src/ideogram4", type=Path)
parser.add_argument("--work", default="build/ideogram-reference", type=Path)
parser.add_argument("--reference", action="store_true")
parser.add_argument("--device", default="cpu")
parser.add_argument("--fixture", type=Path, help="Use saved real latent, prompt_embedding and reference tensors")
parser.add_argument("--precise-gemm", action="store_true", help="Disable BF16 partial-reduction rounding in PyTorch")
parser.add_argument("--math-sdpa", action="store_true", help="Use PyTorch math attention for comparison")
parser.add_argument("--latent-side", type=int, default=12,
                    help="Fixture side in latent tokens; default 12 exercises batched wide attention")
args = parser.parse_args()
if args.precise_gemm:
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
if args.latent_side < 1:
    parser.error("--latent-side must be positive")
args.work.mkdir(parents=True, exist_ok=True)
# Load only the mathematical model module, without optional API/provider imports.
package = types.ModuleType("ideogram4")
package.__path__ = [str(args.source.resolve())]
sys.modules["ideogram4"] = package
upstream = importlib.import_module("ideogram4.modeling_ideogram4_6")
# Use the actual pipeline position function without importing its model loaders.
pipeline_path = args.source / "pipeline_ideogram4_6.py"
pipeline = ast.parse(pipeline_path.read_text(encoding="utf-8"))
pipeline_class = next(n for n in pipeline.body if isinstance(n, ast.ClassDef)
                      and n.name == "Ideogram4_6Pipeline")
position_method = next(n for n in pipeline_class.body if isinstance(n, ast.FunctionDef)
                       and n.name == "_reference_position_ids")
position_scope = {"torch": torch}
exec(compile(ast.Module(body=[position_method], type_ignores=[]), str(pipeline_path), "exec"),
     position_scope)
torch.set_num_threads(4)
torch.manual_seed(42)
side = args.latent_side
image_tokens = side * side
fixture = {"latent": torch.randn(side, side, 128),
           "prompt_embedding": torch.randn(3, 53248), "time": torch.tensor([.375])}
if args.reference:
    fixture["reference"] = torch.randn(2, 2, 512)
    fixture["reference_2"] = torch.randn(1, 3, 512)
if args.fixture:
    fixture = load_file(args.fixture)
    assert fixture["latent"].shape[0] == fixture["latent"].shape[1], "square fixture required"
    side = fixture["latent"].shape[0]
    image_tokens = side * side
text_tokens = fixture["prompt_embedding"].shape[0]
reference_keys = [key for key in ("reference", "reference_2") if key in fixture]
source = args.work / "input.safetensors"
native = args.work / "native.safetensors"
save_file(fixture, source)
subprocess.run([str(args.probe.resolve()), "transformer", str(args.model.resolve()), str(source), str(native)], check=True)

attention = (torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
             if args.math_sdpa else nullcontext())
with attention, torch.inference_mode(), safe_open(args.model, framework="pt", device="cpu") as weights:
    keys = set(weights.keys())

    class ConvRotLinear(torch.nn.Module):
        """Replace only the quantized projections inside the upstream blocks."""

        def __init__(self, name):
            super().__init__()
            state = json.loads(bytes(weights.get_tensor(name + ".comfy_quant").tolist()))
            if state["format"] == "int8_tensorwise":
                self.group = state.get("convrot_groupsize", 256) if state.get("convrot") else 1
                codes = weights.get_tensor(name + ".weight").to(args.device)
                scales = weights.get_tensor(name + ".weight_scale").to(args.device)
                self.matrix = (codes.float() * scales.reshape(-1, 1)).bfloat16()
                self.channel = None
            else:
                self.matrix, self.channel = decode_packed(weights, name, state, args.device)

        def forward(self, x):
            if self.channel is None:
                return F.linear(rotate(x, self.group), self.matrix)
            return packed_linear(x, self.matrix, self.channel)

    def get(name):
        return weights.get_tensor(name).to(args.device, torch.bfloat16)

    def linear(x, p):
        return F.linear(x, get(p + ".weight"), get(p + ".bias") if p + ".bias" in keys else None)

    def module(cls, prefix, *ctor, **kwargs):
        with torch.device("meta"):
            obj = cls(*ctor, **kwargs)
        for path, layer in list(obj.named_modules()):
            name = prefix + "." + path
            if (isinstance(layer, torch.nn.Linear) and layer.bias is None
                    and name + ".comfy_quant" in keys):
                obj.set_submodule(path, ConvRotLinear(name))
        state = {k: get(prefix + "." + k) for k in obj.state_dict()}
        obj.load_state_dict(state, assign=True)
        return obj.eval()

    latent = fixture["latent"].to(args.device, torch.bfloat16).flatten(0, 1)
    context = fixture["prompt_embedding"].to(args.device, torch.bfloat16)
    t = fixture["time"].to(args.device, torch.bfloat16)
    embed = module(upstream.Ideogram4_6EmbedScalar, "t_embedding", 4608, (0., 1.))
    adaln = F.silu(linear(embed(t), "adaln_proj"))
    image = get("embed_image_indicator.weight")
    reference = get("reference_latent_indicator.weight")
    text = linear(F.rms_norm(context, (53248,), get("llm_cond_norm.weight"), 1e-6), "llm_cond_proj")
    pieces = [text + image[0] + reference[0]]
    positions = [torch.arange(text_tokens)[:, None].expand(-1, 3)]

    def image_positions(h, w):
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        return torch.stack([torch.zeros_like(yy), yy, xx], -1).flatten(0, 1) + 65536

    if reference_keys:
        for key in reference_keys:
            ref = fixture[key].to(args.device, torch.bfloat16).flatten(0, 1)
            pieces.append(linear(ref, "ref_latent_proj") + image[0] + reference[1])
        grids = [tuple(fixture[key].shape[:2]) for key in reference_keys]
        positions.append(position_scope["_reference_position_ids"](None, grids, text_tokens))
    pieces.append(linear(latent, "input_proj") + image[1] + reference[0])
    positions.append(image_positions(side, side))
    x = torch.cat(pieces)[None]
    pos = torch.cat(positions)[None].to(args.device)
    rope = upstream.Ideogram4_6MRoPE(256, 5000000, (24, 20, 20)).to(args.device)
    cosine, sine = [v.to(torch.bfloat16) for v in rope(pos)]
    segments = torch.ones(x.shape[:2], device=args.device, dtype=torch.long)
    for i in range(34):
        block = module(upstream.Ideogram4_6TransformerBlock, f"layers.{i}",
                       4608, 12288, 18, 1e-5, 512)
        x = block(x, segments, cosine, sine, adaln[:, None])
        del block
        if i % 8 == 0:
            print(f"upstream block {i}", flush=True)
    final = module(upstream.Ideogram4_6FinalLayer, "final_layer", 4608, 128, 512)
    expected = final(x[:, -image_tokens:], adaln[:, None]).float().cpu().reshape(image_tokens, 128)
    save_file({"output": expected}, args.work / "expected.safetensors")
actual = load_file(native)["output"]
error = (expected - actual).norm() / expected.norm()
print(f"relative L2: {error.item():.6%}")
(args.work / "report.json").write_text(json.dumps({
    "relative_l2": float(error), "device": args.device,
    "math_sdpa": args.math_sdpa,
    "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    "fixture": str(args.fixture) if args.fixture else None,
}, indent=2) + "\n")
assert torch.isfinite(actual).all() and error < .04, error
