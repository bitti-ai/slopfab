// Shared causal DAC graph. The enclosing Codec implements the device operations.
  Matrix transform(Matrix x, const std::string& p, int layers, int window) {
    for (int i = 0; i < layers; i++) {
      auto name = p + ".layers." + std::to_string(i) + ".";
      auto qkv = linear(norm(x, name + "attention_norm"), name + "attention.wqkv", 3072);
      auto att = attention(qkv, window);
      auto projected = linear(att, name + "attention.wo", 1024);
      activate(x, 2, name + "attention_layer_scale.gamma", &projected);
      auto f = norm(x, name + "ffn_norm");
      auto gate = linear(f, name + "feed_forward.w1", 3072);
      auto up = linear(f, name + "feed_forward.w3", 3072);
      activate(gate, 3, {}, &up);
      auto down = linear(gate, name + "feed_forward.w2", 1024);
      activate(x, 2, name + "ffn_layer_scale.gamma", &down);
    }
    return norm(x, p + ".norm");
  }

  Matrix resample(Matrix x, bool up) {
    for (int i = 0; i < 2; ++i) {
      auto p = std::string(up ? "quantizer.upsample." : "quantizer.downsample.") +
               std::to_string(i) + ".";
      x = conv(x, p + "0.conv", 1024, 2, 2, 1, up);
      p += "1.";
      auto y = depthwise(x, p);
      y = linear(norm(y, p + "norm", true), p + "pwconv1", 4096, true);
      activate(y, 4);
      y = linear(y, p + "pwconv2", 1024, true);
      activate(x, 2, p + "gamma", &y);
    }
    return x;
  }

  void residuals(Matrix& x, const std::string& p, int start) {
    int dilation = 1;
    for (int i = start; i < start + 3; i++, dilation *= 3) {
      auto q = p + std::to_string(i) + ".block.";
      auto y = clone(x);
      activate(y, 1, q + "0.alpha");
      y = conv(y, q + "1.conv", x.c, 7, 1, dilation);
      activate(y, 1, q + "2.alpha");
      y = linear(y, q + "3.conv", x.c, true);
      activate(x, 2, {}, &y);
    }
  }

  // RVQ operates on just eight coordinates per code. Keep the small tables on
  // the host and use the exact cosine nearest neighbor for voice references.
  std::vector<float> quantize(Codes* codes, int count, std::vector<float>* residual) {
    std::vector<float> latent(size_t(count) * 1024);
    for (int book = 0; book < 10; book++) {
      std::string p = book ? "quantizer.quantizer.quantizers." + std::to_string(book - 1) + "."
                           : "quantizer.semantic_quantizer.quantizers.0.";
      auto read = [&](const std::string& name, int n) {
        const auto& w = file.at(p + name);
        if (w.dtype != DType::kF32 || w.numel() != n)
          throw std::invalid_argument("invalid Drama 3 codebook: " + p + name);
        return static_cast<const float*>(w.data);
      };
      int size = book ? 1024 : 4096;
      auto table = read("codebook.weight", size * 8);
      auto w = read("out_proj.weight", 8192), b = read("out_proj.bias", 1024);
      for (int t = 0; t < count; t++) {
        if (residual) {
          auto proj = read("in_proj.weight", 8192), bias = read("in_proj.bias", 8);
          float z[8];
          for (int i = 0; i < 8; i++) {
            z[i] = bias[i];
            for (int j = 0; j < 1024; j++)
              z[i] += (*residual)[t * 1024 + j] * proj[i * 1024 + j];
          }
          float best = std::numeric_limits<float>::lowest();
          for (int k = 0; k < size; k++) {
            float dot = 0, sq = 0;
            for (int j = 0; j < 8; j++) {
              float v = table[k * 8 + j];
              dot += v * z[j];
              sq += v * v;
            }
            float score = dot / std::sqrt(std::max(1e-24f, sq));
            if (score > best) {
              best = score;
              codes[t][book] = k;
            }
          }
        }
        auto v = table + 8 * codes[t][book];
        for (int i = 0; i < 1024; i++) {
          float y = b[i];
          for (int j = 0; j < 8; j++)
            y += v[j] * w[i * 8 + j];
          latent[t * 1024 + i] += y;
          if (residual)
            (*residual)[t * 1024 + i] -= y;
        }
      }
    }
    return latent;
  }

public:
  std::vector<Codes> reference(const std::vector<float>& audio) {
    int frames = int((audio.size() + hop - 1) / hop);
    auto x = upload(audio, frames * hop, 1);
    x = conv(x, "encoder.block.0.conv", 64, 7);
    int index = 1;
    for (int stride : {2, 4, 8, 8}) {
      auto p = "encoder.block." + std::to_string(index++) + ".block.";
      residuals(x, p, 0);
      activate(x, 1, p + "3.alpha");
      x = conv(x, p + "4.conv", x.c * 2, 2 * stride, stride);
    }
    x = transform(std::move(x), "encoder.block.4.block.5", 4, 512);
    activate(x, 1, "encoder.block.5.alpha");
    x = conv(x, "encoder.block.6.conv", 1024, 3);
    x = transform(resample(std::move(x), false), "quantizer.pre_module", 8, 128);
    auto residual = download(x);
    std::vector<Codes> codes(frames);
    quantize(codes.data(), frames, &residual);
    return codes;
  }

  std::vector<float> waveform(Codes* codes, int count) {
    auto z = quantize(codes, count, nullptr);
    auto x = upload(z, count, 1024);
    x = resample(transform(std::move(x), "quantizer.post_module", 8, 128), true);
    x = conv(x, "decoder.model.0.conv", 1536, 7);
    int index = 1;
    for (int stride : {8, 8, 4, 2}) {
      auto p = "decoder.model." + std::to_string(index++) + ".block.";
      activate(x, 1, p + "0.alpha");
      x = conv(x, p + "1.conv", x.c / 2, 2 * stride, stride, 1, true);
      residuals(x, p, 2);
    }
    activate(x, 1, "decoder.model.5.alpha");
    x = conv(x, "decoder.model.6.conv", 1, 7);
    activate(x, 5);
    auto pcm = download(x);
    if (!std::all_of(pcm.begin(), pcm.end(), [](float v) {
          return std::isfinite(v);
        }))
      throw std::runtime_error("Drama 3 codec produced non-finite audio");
    return pcm;
  }
