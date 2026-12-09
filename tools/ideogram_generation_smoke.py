"""Exercise Ideogram through the C ABI with real local weights, pixels and cancellation."""
import argparse
import ctypes as C
from pathlib import Path
import math

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--library", required=True, type=Path)
parser.add_argument("--weights", default="weights", type=Path)
parser.add_argument("--text-only", action="store_true", help="Generate without source images or masks")
parser.add_argument("--backend", choices=["cuda", "vulkan"], default="cuda")
parser.add_argument("--transformer", type=Path, help="Override transformer, including INT8 ConvRot")
parser.add_argument("--text-encoder", type=Path, help="Override Qwen3-VL-8B, including INT8 ConvRot")
parser.add_argument("--steps", type=int, default=12)
parser.add_argument("--output", type=Path, help="Save the rendered image as a portable pixmap")
args = parser.parse_args()
dll = C.CDLL(str(args.library.resolve()))
handle = C.c_void_p


def bind(name, arguments, result=C.c_int):
    function = getattr(dll, name)
    function.argtypes, function.restype = arguments, result
    return function


error = bind("slopfab_last_error", [], C.c_char_p)


def check(code):
    if code:
        raise RuntimeError(f"{code}: {error().decode()}")


class Output(C.Structure):
    _fields_ = [("video", C.POINTER(C.c_float)), ("video_float_count", C.c_size_t),
                ("channels", C.c_int32), ("frames", C.c_int32), ("width", C.c_int32), ("height", C.c_int32),
                ("audio", C.POINTER(C.c_float)), ("audio_float_count", C.c_size_t),
                ("audio_channels", C.c_int32), ("audio_sample_rate", C.c_int32), ("audio_frames", C.c_int64),
                ("fps", C.c_double)] + [(name, C.c_double) for name in
                ("seconds_conditioning", "seconds_denoise", "seconds_video_decode", "seconds_audio_decode", "seconds_total")] + [
                ("steps_computed", C.c_int32), ("steps_skipped", C.c_int32)]


request = bind("slopfab_request_create", [], handle)()
generation = handle()
destroy = bind("slopfab_generation_destroy", [handle], None)
start = bind("slopfab_generation_start", [handle, handle, handle, C.POINTER(handle)])
wait = bind("slopfab_generation_wait", [handle, C.c_int])
class Progress(C.Structure):
    _fields_ = [("stage", C.c_int32), ("step", C.c_int32), ("total_steps", C.c_int32), ("elapsed_seconds", C.c_double)]

last_progress = None
@C.CFUNCTYPE(None, C.POINTER(Progress), handle)
def progress(event, _):
    global last_progress
    value = event.contents
    key = (value.stage, value.step)
    if key != last_progress:
        print(f"stage={value.stage} step={value.step}/{value.total_steps} elapsed={value.elapsed_seconds:.1f}s", flush=True)
        last_progress = key

try:
    check(bind("slopfab_request_set_model_family", [handle, C.c_char_p])(request, b"ideogram4.6"))
    set_path = bind("slopfab_request_set_model_path", [handle, C.c_int, C.c_char_p])
    for kind, path in [(0, args.transformer or args.weights/"transformer/ideogram_4.6_bf16.safetensors"),
                       (1, args.text_encoder or args.weights/"qwen3-vl-8b-instruct.safetensors"),
                       (3, args.weights/"vae/flux2-vae.safetensors")]:
        check(set_path(request, kind, str(path.resolve()).encode()))
    check(bind("slopfab_request_set_model_family", [handle, C.c_char_p])(request, b""))
    check(bind("slopfab_request_set_prompt", [handle, C.c_char_p])(request, (b"A blue ceramic vase on a wooden table" if args.text_only else b"Make the object blue")))
    check(bind("slopfab_request_set_resolution", [handle, C.c_int, C.c_int])(request, 256, 256))
    check(bind("slopfab_request_set_steps", [handle, C.c_int])(request, args.steps))
    check(bind("slopfab_request_set_inference_backend", [handle, C.c_int])(request, int(args.backend == "vulkan")))
    if args.backend == "vulkan":
        check(bind("slopfab_request_set_vulkan_arithmetic", [handle, C.c_int])(request, 1))
    check(bind("slopfab_request_set_attention", [handle, C.c_char_p])(request, b"flash2"))
    if not args.text_only:
        source=bytes(v for y in range(256) for x in range(256) for v in (x,y,120))
        rgb=(C.c_uint8*len(source)).from_buffer_copy(source)
        set_edit=bind("slopfab_request_set_image_edit_rgb24",[handle,C.POINTER(C.c_uint8),C.c_size_t,C.c_int,C.c_int,C.c_size_t,C.c_int,C.c_int,C.c_int,C.c_int,C.c_float,C.c_int])
        check(set_edit(request,rgb,len(source),256,256,256*3,0,0,256,256,1.,0))
        coverage=bytes(255 if (x-128)**2+(y-128)**2<80**2 else 0 for y in range(256) for x in range(256))
        mask=(C.c_uint8*len(coverage)).from_buffer_copy(coverage)
        check(bind("slopfab_request_set_image_edit_mask_u8",[handle,C.POINTER(C.c_uint8),C.c_size_t,C.c_int,C.c_int,C.c_size_t])(request,mask,len(coverage),256,256,256))
    check(start(request, C.cast(progress, handle), None, C.byref(generation)))
    status = wait(generation, -1)
    if status:
        raise RuntimeError(bind("slopfab_generation_error", [handle], C.c_char_p)(generation).decode())
    output = Output()
    check(bind("slopfab_generation_output", [handle, C.POINTER(Output)])(generation, C.byref(output)))
    assert (output.width, output.height, output.frames, output.channels) == (256, 256, 1, 3)
    assert output.audio_float_count == 0 and output.video_float_count == 256*256*3
    pixels = output.video[:output.video_float_count]
    assert all(math.isfinite(p) and 0 <= p <= 1 for p in pixels)
    assert max(pixels)-min(pixels) > .01
    if not args.text_only:
        for i,alpha in enumerate(coverage):
            if alpha==0:
                for c in range(3):assert abs(pixels[c*256*256+i]-source[i*3+c]/255)<1e-7
    assert output.steps_computed == args.steps
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(b"P6\n256 256\n255\n" + bytes(
            round(pixels[c*256*256+i]*255) for i in range(256*256) for c in range(3)))
    destroy(generation)
    generation = handle()
    check(start(request, C.cast(progress, handle), None, C.byref(generation)))
    bind("slopfab_generation_cancel", [handle], None)(generation)
    assert wait(generation, -1) == -8, "expected cancellation"
    print("Ideogram C API", "text-to-image" if args.text_only else "masked edit", "generation, pixels and cancellation passed")
finally:
    if generation:
        destroy(generation)
    bind("slopfab_request_destroy", [handle], None)(request)
