// Common FLUX.1 / FLUX.2 graph, included inside the CUDA and Vulkan VAE namespaces.
namespace {
Image upload_image(Runtime& rt, const std::vector<float>& input, int h, int w, int channels) {
  if (h <= 0 || w <= 0 || input.size() != size_t(h) * w * channels)
    throw std::invalid_argument("FLUX VAE input dimensions");
#ifdef SLOPFAB_IMAGE_VULKAN
  Image x(rt, h, w, channels);
  x.data = rt.engine->upload(input, h * w, channels, true);
#else
  Image x(h, w, channels);
  SLOPFAB_CUDA_CHECK(cudaMemcpy(x.data.get(), input.data(), input.size() * sizeof(float),
                               cudaMemcpyHostToDevice));
#endif
  return x;
}

std::vector<float> download_image(Runtime& rt, Image& x) {
  std::vector<float> values(size_t(x.h) * x.w * x.c);
#ifdef SLOPFAB_IMAGE_VULKAN
  rt.engine->flush();
  rt.engine->context.download(x.data, values.data(), values.size());
#else
  SLOPFAB_CUDA_CHECK(cudaMemcpy(values.data(), x.data.get(), values.size() * sizeof(float),
                               cudaMemcpyDeviceToHost));
#endif
  return values;
}

std::vector<float> encode_moments(Runtime& rt, const std::vector<float>& input, int height,
                                  int width, int channels) {
  if (height % 16 || width % 16)
    throw std::invalid_argument("FLUX VAE encoding needs the 16-pixel lattice");
#ifndef SLOPFAB_IMAGE_VULKAN
  const char* blocks = rt.checkpoint.find("decoder.mid.block_1.norm1.weight")
                           ? "encoder.down." : "encoder.down_blocks.";
  rt.prefetch_layers(blocks, 4, "Image encoder", true);
#endif
  auto x = conv(rt, upload_image(rt, input, height, width, 3), "encoder.conv_in");
#ifndef SLOPFAB_IMAGE_VULKAN
  rt.begin_layers(blocks, 4, "Image encoder", true);
#endif
  for (int i = 0; i < 4; ++i) {
#ifndef SLOPFAB_IMAGE_VULKAN
    rt.acquire_layer(i, i + 1);
#endif
    const std::string p = "encoder.down_blocks." + std::to_string(i);
    for (int j = 0; j < 2; ++j)
      x = resnet(rt, std::move(x), p + ".resnets." + std::to_string(j));
    if (i < 3)
      x = conv(rt, x, p + ".downsamplers.0.conv", 2);
#ifndef SLOPFAB_IMAGE_VULKAN
    rt.finish_layer();
#endif
  }
  x = resnet(rt, std::move(x), "encoder.mid_block.resnets.0");
  x = attention(rt, std::move(x), "encoder.mid_block.attentions.0");
  x = resnet(rt, std::move(x), "encoder.mid_block.resnets.1");
  x = conv(rt, groupnorm(rt, x, "encoder.conv_norm_out"), "encoder.conv_out");
  if (channels == 32)
    x = conv(rt, x, "quant_conv");
  if (x.c != channels * 2)
    throw std::invalid_argument("FLUX VAE encoder posterior channel mismatch");
  return download_image(rt, x);
}

std::vector<float> decode_latent(Runtime& rt, const std::vector<float>& latent, int height,
                                 int width, int channels) {
#ifndef SLOPFAB_IMAGE_VULKAN
  const bool reverse = rt.checkpoint.find("decoder.mid.block_1.norm1.weight") != nullptr;
  const char* blocks = reverse ? "decoder.up." : "decoder.up_blocks.";
  rt.prefetch_layers(blocks, 4, "Image decoder", true, reverse ? 3 : 0, reverse);
#endif
  auto x = upload_image(rt, latent, height, width, channels);
  if (channels == 32)
    x = conv(rt, x, "post_quant_conv");
  x = conv(rt, x, "decoder.conv_in");
  x = resnet(rt, std::move(x), "decoder.mid_block.resnets.0");
  x = attention(rt, std::move(x), "decoder.mid_block.attentions.0");
  x = resnet(rt, std::move(x), "decoder.mid_block.resnets.1");
#ifndef SLOPFAB_IMAGE_VULKAN
  rt.begin_layers(blocks, 4, "Image decoder", true, reverse ? 3 : 0, reverse);
#endif
  for (int block = 0; block < 4; ++block) {
#ifndef SLOPFAB_IMAGE_VULKAN
    rt.acquire_layer(reverse ? 3 - block : block);
#endif
    const std::string p = "decoder.up_blocks." + std::to_string(block);
    for (int layer = 0; layer < 3; ++layer)
      x = resnet(rt, std::move(x), p + ".resnets." + std::to_string(layer));
    if (block < 3)
      x = upsample(rt, x, p + ".upsamplers.0");
#ifndef SLOPFAB_IMAGE_VULKAN
    rt.finish_layer();
#endif
  }
  x = conv(rt, groupnorm(rt, x, "decoder.conv_norm_out"), "decoder.conv_out");
  if (x.c != 3)
    throw std::invalid_argument("FLUX VAE decoder must output RGB");
  const auto pixels = download_image(rt, x);
  // Shared delivery contract is planar RGB in [0,1].
  std::vector<float> planar(pixels.size());
  for (size_t i = 0; i < pixels.size() / 3; ++i)
    for (int c = 0; c < 3; ++c) {
      if (!std::isfinite(pixels[i * 3 + c]))
        throw std::runtime_error("non-finite FLUX VAE output");
      planar[size_t(c) * pixels.size() / 3 + i] =
          std::clamp(pixels[i * 3 + c] * .5f + .5f, 0.f, 1.f);
    }
  return planar;
}
}

std::vector<float> encode_flux1(Runtime& rt, const std::vector<float>& input, int h, int w) {
  auto moments = encode_moments(rt, input, h, w, 16);
  for (size_t i = 1; i < moments.size() / 32; ++i)
    std::copy_n(moments.data() + i * 32, 16, moments.data() + i * 16);
  moments.resize(moments.size() / 2);
  return moments;
}

std::vector<float> decode_flux1(Runtime& rt, const std::vector<float>& latent, int h, int w) {
  return decode_latent(rt, latent, h, w, 16);
}

std::vector<float> encode_flux_image(const std::string& path, const std::vector<uint8_t>& pixels,
                                     int height, int width) {
  Runtime rt(path);
  std::vector<float> input(pixels.size());
  for (size_t i = 0; i < input.size(); ++i)
    input[i] = pixels[i] / 127.5f - 1;
  const auto moments = encode_moments(rt, input, height, width, 32);
  auto mean = to_f32(rt.checkpoint.at("bn.running_mean")),
       var = to_f32(rt.checkpoint.at("bn.running_var"));
  if (mean.size() != 128 || var.size() != 128)
    throw std::invalid_argument("FLUX.2 latent statistics shape");
  const int h = height / 16, w = width / 16;
  std::vector<float> packed(size_t(h) * w * 128);
  for (int y = 0; y < h; ++y)
    for (int xx = 0; xx < w; ++xx)
      for (int c = 0; c < 32; ++c)
        for (int dy = 0; dy < 2; ++dy)
          for (int dx = 0; dx < 2; ++dx) {
            int channel = c * 4 + dy * 2 + dx;
            float v = moments[(size_t(y * 2 + dy) * w * 2 + xx * 2 + dx) * 64 + c];
            packed[(size_t(y) * w + xx) * 128 + channel] =
                (v - mean[channel]) / std::sqrt(var[channel] + 1e-4f);
          }
  return packed;
}

std::vector<float> decode_image(const std::string& path, const std::vector<float>& latent,
                                int height, int width) {
  Runtime rt(path);
  const auto mean = to_f32(rt.checkpoint.at("bn.running_mean"));
  const auto variance = to_f32(rt.checkpoint.at("bn.running_var"));
  if (mean.size() != 128 || variance.size() != 128 || latent.size() != size_t(height) * width * 128)
    throw std::invalid_argument("FLUX.2 VAE requires 128 packed latent channels");
  std::vector<float> unpacked(size_t(height) * width * 128);
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      for (int c = 0; c < 32; ++c)
        for (int dy = 0; dy < 2; ++dy)
          for (int dx = 0; dx < 2; ++dx) {
            const int channel = c * 4 + dy * 2 + dx;
            const float value = latent[(size_t(y) * width + x) * 128 + channel] *
                                    std::sqrt(variance[channel] + 1e-4f) +
                                mean[channel];
            unpacked[(size_t(y * 2 + dy) * width * 2 + x * 2 + dx) * 32 + c] = value;
          }
  return decode_latent(rt, unpacked, height * 2, width * 2, 32);
}
