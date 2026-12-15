# slopfab 0.3.1

## Changes since [0.3.0](release-notes-0.3.0.md)

- [ACE Music v1 Flash](music-models.md) generates songs and instrumentals
  locally on CUDA using a single INT8 ConvRot bundle.
- [Ideogram 4.6](ideogram.md) supports packed W4A8 and W6A8 transformer
  weights on CUDA and Vulkan.
- [DirectStorage](denoising_memory.md#directstorage-on-windows) loads eligible
  H3 weights on CUDA and Vulkan. Vulkan also supports DirectStorage for MOSS
  and Fibo. Windows x64 builds embed the runtime and extract it on first use.
  If DirectStorage is unavailable, Slopfab falls back to staged uploads.
