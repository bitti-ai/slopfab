"""Exercise the shared selector through both public CLI commands, without weights."""
import pathlib
import subprocess
import sys
import tempfile

exe = str(pathlib.Path(sys.argv[1]).resolve())


def run(args, expected=0):
    result = subprocess.run([exe, *args], capture_output=True, text=True)
    assert (result.returncode == 0) == (expected == 0), result.stdout + result.stderr
    return result.stdout + result.stderr


with tempfile.TemporaryDirectory() as directory:
    source = pathlib.Path(directory) / 'input with spaces.mp4'
    source.touch()  # dry-run must not decode media or load models
    standalone = ['video', 'upscale', '--input', str(source), '--out', str(source.with_name('out.y4m')),
                  '--inference-backend', 'cuda', '--dry-run']
    generate = ['requests', 'run', '--prompt', 'test', '--resolution', '32x32', '--frames', '22',
                '--inference-backend', 'cuda', '--dry-run']
    for command in [standalone, generate]:
        for method in ['realesrgan', 'seedvr2', 'imagesr']:
            assert method in run(command + ['--upscale-method', method])
        sr = command + ['--upscale-method', 'imagesr']
        assert 'kandinsky-imagesr-2.0-int8-convrot.safetensors' in run(sr)
        for option, value in [('--upscale-scale', '3'), ('--upscale-tile', '17'),
                              ('--upscale-creativity', '9'), ('--upscale-resolution', '128x128')]:
            run(sr + [option, value], expected=1)
        run(command + ['--upscale-method', 'realesrgan', '--upscale-streaming'], expected=1)
        run(command + ['--upscale-method', 'unknown'], expected=1)
        run(command + ['--upscale-method', 'seedvr2', '--upscale-segment-frames', '6'], expected=1)
        run(command + ['--upscale-method', 'seedvr2', '--upscale-tile', '64'], expected=1)
        assert 'seedvr2' in run(command + ['--upscale-method', 'seedvr2', '--inference-backend', 'vulkan'])
    for scale in [1, 2, 4]:
        dim = scale * 32
        assert f'{dim}x{dim}' in run(generate + ['--upscale-scale', str(scale),
            '--upscale-creativity', '0', '--upscale-streaming', '--upscale-method', 'imagesr',
            '--upscale-vae', 'custom-vae.safetensors', '--upscale-tile', '32'])
    custom = ['--upscale-method', 'seedvr2', '--upscale-resolution', '320x192', '--upscale-tile', '0']
    assert '320x192' in run(generate + custom)
    assert '128x128' in run(generate + ['--upscale-method', 'realesrgan'])
    assert run(['video', 'upscale', '--help']).count('usage:') == 1
    assert '64x64' in run(generate + ['--latent-upscale'])
    assert '96x96' in run(generate + ['--latent-upscale-scale', '3'])
    assert '256x256' in run(generate + ['--latent-upscale', '--upscale-method', 'realesrgan'])
    assert 'custom.safetensors' in run(generate + ['--latent-upscale-model', 'custom.safetensors'])
    assert '64x64' in run(generate + ['--latent-upscale-no-chunking', '--inference-backend', 'vulkan'])
    for scale in ['nan', 'inf', '0.9', '4.1', '2junk', '']:
        run(generate + ['--latent-upscale-scale', scale], expected=1)
