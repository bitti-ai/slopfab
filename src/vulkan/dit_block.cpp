#include "slopfab/vulkan/dit_block.h"
#include "dit_bf16.h"
#include "slopfab/vulkan/lora.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "slopfab/attention.h"
#include "slopfab/dit/checkpoint.h"
#include "slopfab/dtype.h"
#include "slopfab/json.h"
#include "slopfab/nf4.h"
#include "slopfab/w4a8.h"
#include "slopfab/tensor_convert.h"
#include "slopfab/vulkan/linear.h"
#include "slopfab/vulkan/vsa_attention.h"
#include "slopfab/vulkan/veda_attention.h"

namespace slopfab::vulkan {
namespace {

TensorLayout matrix(uint64_t a, uint64_t b) {
  const uint64_t shape[] = {a, b};
  return TensorLayout::contiguous(shape, 2);
}

TensorLayout three(uint64_t a, uint64_t b, uint64_t c) {
  const uint64_t shape[] = {a, b, c};
  return TensorLayout::contiguous(shape, 3);
}

TensorLayout vector(uint64_t n) {
  return TensorLayout::contiguous(&n, 1);
}

uint64_t bytes(const DeviceTensor& t) {
  return t ? t.layout().bytes(t.type()) : 0;
}

uint64_t checked_product(uint64_t a, uint64_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
    throw std::overflow_error(std::string("Vulkan H3 block: ") + what + " overflow");
  return a * b;
}

void validate_config(const H3BlockConfig& c) {
  if ((c.attention_mode == AttentionMode::kVeda) != bool(c.veda) ||
      (c.veda && (c.vsa_tiles || c.veda->layout.total_rows() != c.sequence ||
                  c.veda->bundle.heads != c.heads || c.veda->bundle.head_dim != c.head_dim)))
    throw std::invalid_argument("Vulkan VEDA: missing or incompatible predictor configuration");
  const uint64_t inner = uint64_t(c.heads) * c.head_dim;
  if (c.sequence == 0 || c.hidden == 0 || c.heads == 0 || c.head_dim != 128 || inner == 0 ||
      inner > std::numeric_limits<uint32_t>::max() || c.ffn == 0 || c.timesteps == 0 ||
      c.modalities == 0 || c.adaln_rank == 0 || !std::isnormal(c.epsilon) || c.epsilon <= 0.0f) {
    throw std::invalid_argument("Vulkan H3 block: invalid configuration");
  }
}

void require_shape(const TensorView& v, const std::vector<int64_t>& shape,
                   const std::string& name) {
  if (v.shape != shape)
    throw std::runtime_error("Vulkan H3 block: '" + name + "' has wrong shape");
}

std::vector<uint16_t> bf16_vector(const SafeTensors& st, const std::string& name, uint32_t count) {
  const TensorView& v = st.at(name);
  require_shape(v, {count}, name);
  std::vector<float> wide = to_f32(v);
  std::vector<uint16_t> result(count);
  for (uint32_t i = 0; i < count; ++i)
    result[i] = f32_to_bf16(wide[i]);
  return result;
}

float scalar(const TensorView& v, const std::string& name) {
  std::vector<float> values = to_f32(v);
  if (values.size() != 1 || !std::isfinite(values[0]))
    throw std::runtime_error("Vulkan H3 block: invalid scalar '" + name + "'");
  return values[0];
}

struct ProjectionTag {
  bool full_precision = false;
  bool convrot = false;
  uint32_t convrot_group = 256;
};

ProjectionTag projection_tag(const SafeTensors& st, const std::string& name, uint32_t in) {
  ProjectionTag tag;
  json::Value root;
  if (const auto* local = st.find(name + ".comfy_quant")) {
    // Preserve the historical Vulkan byte-blob descriptor contract, including
    // archives that carry these JSON bytes in a padded F32 storage tensor.
    std::string text(static_cast<const char*>(local->data), local->nbytes);
    while (!text.empty() && (text.back() == '\0' || text.back() == ' ' || text.back() == '\n'))
      text.pop_back();
    if (text.empty()) return tag;
    root = json::parse(text);
  } else {
    root = quantization_state(st, name + ".weight");
  }
  if (const json::Value* full = root.find("full_precision_matrix_mult"))
    tag.full_precision = full->as_bool();
  if (const json::Value* convrot = root.find("convrot"))
    tag.convrot = convrot->as_bool();
  if (const json::Value* group = root.find("convrot_groupsize")) {
    const int64_t value = group->as_int();
    if (value <= 0 || value > UINT32_MAX)
      throw std::runtime_error("Vulkan H3 block: invalid ConvRot group for '" + name + "'");
    tag.convrot_group = static_cast<uint32_t>(value);
  }
  // The checkpoint contract skips ConvRot when K is not group-aligned.
  tag.convrot = tag.convrot && in % tag.convrot_group == 0;
  return tag;
}

// Validate every archive view and decode every host-side metadata value used
// by load_projection, without touching the Vulkan allocator.  Stage::load
// runs this for all six logical projections before it uploads the first byte,
// so even corruption in the final fc2 metadata is allocation-transactional.
void validate_projection_archive(const SafeTensors& st, const std::string& name, uint32_t out,
                                 uint32_t in, uint32_t source_out = 0, uint32_t row_offset = 0) {
  if (source_out == 0)
    source_out = out;
  if (row_offset > source_out || out > source_out - row_offset)
    throw std::invalid_argument("Vulkan H3 block: invalid projection slice");
  const TensorView& w = st.at(name + ".weight");
  const uint64_t elements = checked_product(out, in, "projection elements");
  const uint64_t source_elements = checked_product(source_out, in, "projection source");
  const uint64_t element_offset = checked_product(row_offset, in, "projection offset");
  const TensorView* block_scale = st.find(name + ".weight_scale");
  const bool nvfp4 =
      w.dtype == DType::kU8 && block_scale && block_scale->dtype == DType::kF8E4M3 && in % 64 == 0;
  if (w.dtype == DType::kI8 && is_packed_int8_weight(st, name + ".weight")) {
    validate_packed_int8_weight(st, name + ".weight", source_out, in);
    if (st.find(name + ".pre_quant_scale"))
      throw std::runtime_error("Vulkan H3: W4A8/W6A8 with AWQ pre-scale is unsupported");
  } else if (is_nf4_weight(st, name)) {
    const NF4State state = read_nf4_state(st, name, "Vulkan H3 block");
    if (state.shape != std::vector<int64_t>{source_out, in} || element_offset % 16384 != 0 ||
        elements % 16384 != 0 || w.dtype != DType::kU8 || w.nbytes != (source_elements + 1) / 2)
      throw std::runtime_error("Vulkan H3 block: invalid NF4 projection slice");
    const TensorView& absmax = st.at(name + ".weight.absmax");
    const TensorView& qmap = st.at(name + ".weight.quant_map");
    const TensorView& nested_map = st.at(name + ".weight.nested_quant_map");
    const TensorView& nested_absmax = st.at(name + ".weight.nested_absmax");
    const std::vector<float> map = to_f32(qmap);
    const std::vector<float> nested = to_f32(nested_map);
    const std::vector<float> nested_abs = to_f32(nested_absmax);
    const uint64_t expected_absmax = (source_elements + 63) / 64;
    const uint64_t expected_nested = (expected_absmax + 255) / 256;
    if (absmax.dtype != DType::kU8 || absmax.nbytes != expected_absmax || map.size() != 16 ||
        nested.size() != 256 || nested_abs.size() != expected_nested ||
        element_offset / 16384 + elements / 16384 > nested_abs.size())
      throw std::runtime_error("Vulkan H3 block: invalid NF4 metadata");
  } else if (nvfp4) {
    require_shape(w, {source_out, static_cast<int64_t>(in / 2)}, name + ".weight");
    require_shape(*block_scale, {source_out, static_cast<int64_t>(in / 16)},
                  name + ".weight_scale");
    if (row_offset % 128 != 0 || out % 128 != 0)
      throw std::runtime_error("Vulkan H3 block: NVFP4 row slice is not 128-row aligned");
    const TensorView* global = st.find(name + ".weight_scale_2");
    if (!global)
      throw std::runtime_error("Vulkan H3 block: NVFP4 weight lacks scale_2");
    (void)scalar(*global, name + ".weight_scale_2");
  } else {
    require_shape(w, {source_out, in}, name + ".weight");
    uint64_t element_bytes = 0;
    switch (w.dtype) {
    case DType::kF32:
      element_bytes = 4;
      break;
    case DType::kF16:
    case DType::kBF16:
      element_bytes = 2;
      break;
    case DType::kF8E4M3:
    case DType::kI8:
      element_bytes = 1;
      break;
    default:
      throw std::runtime_error("Vulkan H3 block: unsupported dtype for '" + name + "'");
    }
    if (w.nbytes != source_elements * element_bytes)
      throw std::runtime_error("Vulkan H3 block: projection byte count mismatch");
    if (w.dtype == DType::kF8E4M3) {
      const TensorView* scale = st.find(name + ".weight_scale");
      if (!scale)
        throw std::runtime_error("Vulkan H3 block: FP8 weight lacks scalar scale");
      (void)scalar(*scale, name + ".weight_scale");
      if (const TensorView* input_scale = st.find(name + ".input_scale")) {
        const float value = scalar(*input_scale, name + ".input_scale");
        if (!std::isnormal(value) || value <= 0.0f)
          throw std::runtime_error("Vulkan H3 block: invalid FP8 input scale");
      }
    } else if (w.dtype == DType::kI8) {
      const TensorView& scale = st.at(name + ".weight_scale");
      if (to_f32(scale).size() != source_out)
        throw std::runtime_error("Vulkan H3 block: INT8 scale shape mismatch");
    }
  }
  if (const TensorView* pre = st.find(name + ".pre_quant_scale")) {
    require_shape(*pre, {in}, name + ".pre_quant_scale");
    if (to_f32(*pre).size() != in)
      throw std::runtime_error("Vulkan H3 block: invalid AWQ pre-scale");
  }
  const ProjectionTag tag = projection_tag(st, name, in);
  uint32_t power = 1;
  while (power < tag.convrot_group && power <= UINT32_MAX / 4)
    power *= 4;
  if (tag.convrot && (tag.convrot_group < 4 || tag.convrot_group > 256 ||
                      power != tag.convrot_group || in % tag.convrot_group != 0))
    throw std::runtime_error("Vulkan H3 block: invalid ConvRot metadata");
}

struct Projection {
  LoraProjection lora;
  LinearWeight weight;
  DeviceTensor dense;
  std::shared_ptr<DeviceTensor> slot;
  std::shared_ptr<const void> mapped;
  bool owns_slot = false;
  uint32_t out = 0, in = 0;

  LinearWeightFormat format() const {
    return slot ? LinearWeightFormat::kBFloat16 : weight.format();
  }

  bool streamed() const {
    switch (format()) {
    case LinearWeightFormat::kFloat8E4M3:
    case LinearWeightFormat::kInt8:
    case LinearWeightFormat::kNVFloat4:
    case LinearWeightFormat::kNF4:
    case LinearWeightFormat::kW6A8:
    case LinearWeightFormat::kW4A8:
      return true;
    default:
      return false;
    }
  }

  uint64_t persistent_bytes() const noexcept {
    return weight.resident_bytes() + bytes(dense) + lora.resident_bytes() +
           (owns_slot ? bytes(*slot) : 0);
  }
};

void validate_block_archive(const SafeTensors& st, const std::string& p, const H3BlockConfig& c,
                            bool with_adaln) {
  const uint32_t inner = c.heads * c.head_dim;
  (void)bf16_vector(st, p + "norm1.weight", c.hidden);
  (void)bf16_vector(st, p + "norm2.weight", c.hidden);
  (void)bf16_vector(st, p + "attn.q_norm.weight", c.head_dim);
  (void)bf16_vector(st, p + "attn.k_norm.weight", c.head_dim);
  if (with_adaln) {
    const uint64_t adaln_out =
        checked_product(checked_product(c.modalities, 6, "AdaLN"), c.hidden, "AdaLN");
    const TensorView& aw = st.at(p + "adaln_proj.linear.weight");
    const TensorView& ab = st.at(p + "adaln_proj.linear.bias");
    require_shape(aw, {static_cast<int64_t>(adaln_out),
        c.loras && c.loras->hyperflow() ? 8 : c.adaln_rank}, aw.name);
    require_shape(ab, {static_cast<int64_t>(adaln_out)}, ab.name);
    (void)to_f32(aw);
    (void)to_f32(ab);
  }
  const std::string qkv = p + "attn.qkv_proj";
  if (dit::transformer_qkv_is_interleaved(st)) {
    if (is_packed_int8_weight(st, qkv + ".weight"))
      throw std::runtime_error("Vulkan H3: interleaved W4A8/W6A8 QKV is unsupported");
    dit::validate_interleaved_qkv(st.at(qkv + ".weight"), c.head_dim);
    if (st.at(qkv + ".weight").dtype == DType::kI8)
      dit::validate_interleaved_qkv(st.at(qkv + ".weight_scale"), c.head_dim);
  }
  validate_projection_archive(st, qkv, inner, c.hidden, 3 * inner, 0);
  validate_projection_archive(st, qkv, inner, c.hidden, 3 * inner, inner);
  validate_projection_archive(st, qkv, inner, c.hidden, 3 * inner, 2 * inner);
  validate_projection_archive(st, p + "attn.out_proj", c.hidden, inner);
  validate_projection_archive(st, p + "mlp.fc1", 2 * c.ffn, c.hidden);
  validate_projection_archive(st, p + "mlp.fc2", c.hidden, c.ffn);
}

Projection load_projection(TensorContext& context, const SafeTensors& st, const LoraAdapters* loras,
                           uint32_t rows, const std::string& name, uint32_t out, uint32_t in,
                           uint32_t source_out = 0, uint32_t row_offset = 0,
                           uint32_t head_dim = 128, H3BF16Slots* slots = nullptr,
                           size_t index = 0) {
  if (source_out == 0)
    source_out = out;
  if (row_offset > source_out || out > source_out - row_offset)
    throw std::invalid_argument("Vulkan H3 block: invalid projection slice");
  const TensorView& w = st.at(name + ".weight");
  LinearWeightUpload u;
  u.out_features = out;
  u.in_features = in;
  std::vector<float> scale_storage, map_storage, nested_map_storage, nested_absmax_storage;
  std::vector<uint16_t> pre_scale_storage;
  std::vector<uint8_t> reordered;
  const uint64_t elements = checked_product(out, in, "projection elements");
  const uint64_t source_elements = checked_product(source_out, in, "projection source");
  const uint64_t element_offset = checked_product(row_offset, in, "projection offset");

  const TensorView* block_scale = st.find(name + ".weight_scale");
  const bool nvfp4 =
      w.dtype == DType::kU8 && block_scale && block_scale->dtype == DType::kF8E4M3 && in % 64 == 0;
  if (w.dtype == DType::kI8 && is_packed_int8_weight(st, name + ".weight")) {
    validate_packed_int8_weight(st, name + ".weight", source_out, in);
    const auto& groups = st.at(name + ".weight_s_rel");
    auto all_scales = to_f32(st.at(name + ".weight_s_channel"));
    scale_storage.assign(all_scales.begin() + row_offset, all_scales.begin() + row_offset + out);
    const auto packed = read_packed_int8_state(st, name + ".weight", "Vulkan H3");
    if (packed.bits == 4)
      map_storage = to_f32(st.at(name + ".weight_codebook"));
    u.format = packed.bits == 6 ? LinearWeightFormat::kW6A8 : LinearWeightFormat::kW4A8;
    u.packed_group_size = packed.group_size;
    u.data = static_cast<const uint8_t*>(w.data) + element_offset * packed.bits / 8;
    u.data_bytes = elements * packed.bits / 8;
    u.block_scale = static_cast<const uint8_t*>(groups.data) + element_offset / packed.group_size;
    u.block_scale_count = elements / packed.group_size;
    u.weight_scale = scale_storage.data();
    u.weight_scale_count = out;
    u.w4_codebook = map_storage.empty() ? nullptr : map_storage.data();
    u.w4_codebook_count = map_storage.size();
  } else if (is_nf4_weight(st, name)) {
    const NF4State state = read_nf4_state(st, name, "Vulkan H3 block");
    if (state.shape != std::vector<int64_t>{source_out, in} || element_offset % 16384 != 0 ||
        elements % 16384 != 0)
      throw std::runtime_error("Vulkan H3 block: NF4 projection slice is not nested-block aligned");
    const TensorView& absmax = st.at(name + ".weight.absmax");
    const TensorView& qmap = st.at(name + ".weight.quant_map");
    const TensorView& nested_map = st.at(name + ".weight.nested_quant_map");
    const TensorView& nested_absmax = st.at(name + ".weight.nested_absmax");
    map_storage = to_f32(qmap);
    nested_map_storage = to_f32(nested_map);
    nested_absmax_storage = to_f32(nested_absmax);
    u.format = LinearWeightFormat::kNF4;
    u.data = static_cast<const uint8_t*>(w.data) + element_offset / 2;
    u.data_bytes = elements / 2;
    u.nf4_absmax = static_cast<const uint8_t*>(absmax.data) + element_offset / 64;
    u.nf4_absmax_count = elements / 64;
    u.nf4_quant_map = map_storage.data();
    u.nf4_quant_map_count = map_storage.size();
    u.nf4_nested_quant_map = nested_map_storage.data();
    u.nf4_nested_quant_map_count = nested_map_storage.size();
    const uint64_t nested_begin = element_offset / 16384;
    const uint64_t nested_count = elements / 16384;
    if (nested_begin + nested_count > nested_absmax_storage.size())
      throw std::runtime_error("Vulkan H3 block: NF4 nested scale slice escapes tensor");
    u.nf4_nested_absmax = nested_absmax_storage.data() + nested_begin;
    u.nf4_nested_absmax_count = nested_count;
    u.nf4_nested_offset = state.nested_offset;
  } else if (nvfp4) {
    require_shape(w, {source_out, static_cast<int64_t>(in / 2)}, name + ".weight");
    require_shape(*block_scale, {source_out, static_cast<int64_t>(in / 16)},
                  name + ".weight_scale");
    if (row_offset % 128 != 0 || out % 128 != 0)
      throw std::runtime_error("Vulkan H3 block: NVFP4 row slice is not 128-row aligned");
    const TensorView* global = st.find(name + ".weight_scale_2");
    if (!global)
      throw std::runtime_error("Vulkan H3 block: NVFP4 weight lacks scale_2");
    u.format = LinearWeightFormat::kNVFloat4;
    u.data = static_cast<const uint8_t*>(w.data) + element_offset / 2;
    u.data_bytes = elements / 2;
    u.block_scale = static_cast<const uint8_t*>(block_scale->data) + element_offset / 16;
    u.block_scale_count = elements / 16;
    u.global_scale = scalar(*global, name + ".weight_scale_2");
  } else {
    require_shape(w, {source_out, in}, name + ".weight");
    uint64_t element_bytes = 0;
    switch (w.dtype) {
    case DType::kF32:
      u.format = LinearWeightFormat::kFloat32;
      element_bytes = 4;
      break;
    case DType::kF16:
      u.format = LinearWeightFormat::kFloat16;
      element_bytes = 2;
      break;
    case DType::kBF16:
      u.format = LinearWeightFormat::kBFloat16;
      element_bytes = 2;
      break;
    case DType::kF8E4M3:
      u.format = LinearWeightFormat::kFloat8E4M3;
      element_bytes = 1;
      break;
    case DType::kI8:
      u.format = LinearWeightFormat::kInt8;
      element_bytes = 1;
      break;
    default:
      throw std::runtime_error("Vulkan H3 block: unsupported dtype for '" + name + "'");
    }
    if (w.nbytes != source_elements * element_bytes)
      throw std::runtime_error("Vulkan H3 block: projection byte count mismatch");
    u.data = static_cast<const uint8_t*>(w.data) + element_offset * element_bytes;
    u.data_bytes = elements * element_bytes;
    if (u.format == LinearWeightFormat::kFloat8E4M3) {
      const TensorView* sv = st.find(name + ".weight_scale");
      if (!sv)
        throw std::runtime_error("Vulkan H3 block: FP8 weight lacks scalar scale");
      scale_storage = {scalar(*sv, name + ".weight_scale")};
      u.weight_scale = scale_storage.data();
      u.weight_scale_count = 1;
      if (const TensorView* input_scale = st.find(name + ".input_scale")) {
        u.fp8_input_scale = scalar(*input_scale, name + ".input_scale");
        u.has_fp8_input_scale = true;
      }
    } else if (u.format == LinearWeightFormat::kInt8) {
      const TensorView& sv = st.at(name + ".weight_scale");
      std::vector<float> all = to_f32(sv);
      if (all.size() != source_out)
        throw std::runtime_error("Vulkan H3 block: INT8 scale shape mismatch");
      scale_storage.assign(all.begin() + row_offset, all.begin() + row_offset + out);
      u.weight_scale = scale_storage.data();
      u.weight_scale_count = out;
    }
  }
  if (name.size() >= 14 && name.compare(name.size() - 14, 14, ".attn.qkv_proj") == 0 &&
      dit::transformer_qkv_is_interleaved(st)) {
    reordered = dit::deinterleave_qkv_rows(w, head_dim, row_offset, out);
    u.data = reordered.data();
    u.data_bytes = reordered.size();
    if (u.format == LinearWeightFormat::kInt8) {
      const auto scales =
          dit::deinterleave_qkv_rows(st.at(name + ".weight_scale"), head_dim, row_offset, out);
      TensorView view = st.at(name + ".weight_scale");
      view.shape = {out, 1};
      view.data = scales.data();
      view.nbytes = scales.size();
      scale_storage = to_f32(view);
      u.weight_scale = scale_storage.data();
    }
  }
  if (const TensorView* pre = st.find(name + ".pre_quant_scale")) {
    require_shape(*pre, {in}, name + ".pre_quant_scale");
    std::vector<float> wide = to_f32(*pre);
    pre_scale_storage.resize(in);
    for (uint32_t i = 0; i < in; ++i)
      pre_scale_storage[i] = f32_to_bf16(wide[i]);
    u.pre_quant_scale_bf16 = pre_scale_storage.data();
    u.pre_quant_scale_count = in;
  }
  const ProjectionTag tag = projection_tag(st, name, in);
  u.full_precision_matrix_mult = tag.full_precision;
  u.convrot = tag.convrot;
  u.convrot_group = tag.convrot_group;
  if (is_packed_int8(u.format)) {
    u.convrot = true;
    u.convrot_group = 256;
  }
  Projection result;
  result.out = out;
  result.in = in;
  // Deinterleaved QKV and overlay replacements may point outside the mapped
  // base. Only defer unmodified, directly addressable BF16 matrices.
  if (slots && u.format == LinearWeightFormat::kBFloat16 && !u.convrot &&
      !u.pre_quant_scale_count && slots->contains(u.data, u.data_bytes)) {
    auto& slot = slots->matrices.at(index);
    if (!slot) {
      slot = std::make_shared<DeviceTensor>(context.allocate(matrix(out, in), ScalarType::kBFloat16));
      result.owns_slot = true;
    }
    result.slot = slot;
    result.mapped = std::shared_ptr<const void>(slots->mapping, u.data);
  } else {
    result.weight = LinearWeight::upload(context, u, &st);
  }
  if (loras)
    if (const auto* f = loras->find(name))
      result.lora.load(context, *f, row_offset, out, rows);
  if (loras && name.size() >= 14 && name.compare(name.size() - 14, 14, ".attn.qkv_proj") == 0) {
    const char* suffix = row_offset == 0 ? "to_q" : row_offset == out ? "to_k" : "to_v";
    if (const auto* f = loras->find(name.substr(0, name.size() - 8) + suffix))
      result.lora.load(context, *f, 0, out, rows);
  }
  // Quantized projections stay packed. Retaining a BF16 copy of every INT8
  // or FP8 matrix adds ~36 GiB across the main stack alone. Their exact
  // materialization uses the same shared slot already used for NVFP4.
  if (!result.streamed() && u.format != LinearWeightFormat::kBFloat16) {
    result.dense = context.allocate(matrix(out, in), ScalarType::kBFloat16);
    TensorBatch batch = context.begin_batch();
    result.weight.materialize_bf16(batch, result.dense);
    batch.submit().wait();
  }
  return result;
}

} // namespace

struct ExactH3BlockScratch::Impl {
  TensorContext* context = nullptr;
  H3BlockConfig config;
  uint32_t modulation_rows = 0;
  DeviceTensor modulation, normed, q, k, v, attention, branch, fused, activation;
  DeviceTensor hidden_a, hidden_b, inner_a, inner_b, ffn_a, ffn_b;
  StreamedNVFP4WeightCache cache;
  LoraScratch lora;
  DenseGemmPlan q_plan, k_plan, v_plan, out_plan, fc1_plan, fc2_plan;
  H3AttentionPlan attention_plan;
  VsaAttentionPlan vsa_plan;
  VedaAttentionPlan veda_plan;
  DeviceTensor compress_gate;

  explicit Impl(TensorContext& owner, const H3BlockConfig& c) : context(&owner), config(c) {
    const uint32_t inner = c.heads * c.head_dim;
    modulation_rows = c.timesteps * c.modalities;
    const uint64_t logical_table = checked_product(modulation_rows, c.hidden, "modulation");
    const uint64_t align_elements =
        std::max<uint64_t>(1, (owner.storage_binding_alignment() + 3) / 4);
    const uint64_t table_stride =
        ((logical_table + align_elements - 1) / align_elements) * align_elements;
    modulation = owner.allocate(vector(checked_product(6, table_stride, "modulation arena")));
    normed = owner.allocate(matrix(c.sequence, c.hidden), ScalarType::kBFloat16);
    q = owner.allocate(three(c.sequence, c.heads, c.head_dim), ScalarType::kBFloat16);
    k = owner.allocate(three(c.sequence, c.heads, c.head_dim), ScalarType::kBFloat16);
    v = owner.allocate(three(c.sequence, c.heads, c.head_dim), ScalarType::kBFloat16);
    attention = owner.allocate(matrix(c.sequence, inner), ScalarType::kBFloat16);
    branch = owner.allocate(matrix(c.sequence, c.hidden), ScalarType::kBFloat16);
    fused = owner.allocate(matrix(c.sequence, 2ull * c.ffn), ScalarType::kBFloat16);
    activation = owner.allocate(matrix(c.sequence, c.ffn), ScalarType::kBFloat16);
    const uint64_t largest = std::max(
        {checked_product(inner, c.hidden, "q"), checked_product(c.hidden, inner, "out"),
         checked_product(2ull * c.ffn, c.hidden, "fc1"), checked_product(c.hidden, c.ffn, "fc2")});
    cache = StreamedNVFP4WeightCache::create(owner, largest);
    auto plan = [&](uint32_t out, uint32_t in) {
      return DenseGemmPlan::create(
          owner, {c.sequence, out, in, DenseGemmMode::kBFloat16, DenseGemmBias::kNone, false});
    };
    q_plan = plan(inner, c.hidden);
    k_plan = plan(inner, c.hidden);
    v_plan = plan(inner, c.hidden);
    out_plan = plan(c.hidden, inner);
    fc1_plan = plan(2 * c.ffn, c.hidden);
    fc2_plan = plan(c.hidden, c.ffn);
    if (c.vsa_tiles) {
      if (c.vsa_tiles->row_tiles.size() != c.sequence)
        throw std::invalid_argument("Vulkan H3 block: VSA sequence mismatch");
      vsa_plan = VsaAttentionPlan::create(owner, *c.vsa_tiles, c.heads, c.head_dim);
      compress_gate = owner.allocate(matrix(c.sequence, inner), ScalarType::kBFloat16);
    } else {
      attention_plan = H3AttentionPlan::create(
          owner, {c.sequence, c.heads, c.head_dim, exact_attention_scale(c.head_dim),
                  c.veda ? AttentionMode::kFlash2 : c.attention_mode});
      if (c.veda)
        veda_plan = VedaAttentionPlan::create(owner, c.veda);
    }
  }

  uint64_t reserved() const noexcept {
    return bytes(modulation) + bytes(normed) + bytes(q) + bytes(k) + bytes(v) + bytes(attention) +
           bytes(branch) + bytes(fused) + bytes(activation) + bytes(hidden_a) + bytes(hidden_b) +
           bytes(inner_a) + bytes(inner_b) + bytes(ffn_a) + bytes(ffn_b) + bytes(compress_gate) +
           vsa_plan.workspace_bytes() + veda_plan.workspace_bytes() + lora.reserved_bytes() +
           cache.dense_bytes() + attention_plan.workspace_bytes();
  }
};

struct ExactH3BlockStage::Impl {
  struct Weights {
    mutable DeviceTensor veda_projection;
    int layer = -1;
    DeviceTensor norm1, norm2, q_norm, k_norm, adaln_w, adaln_b;
    Projection q, k, v, out, fc1, fc2, compress_gate;

    uint64_t bytes() const noexcept {
      return ::slopfab::vulkan::bytes(norm1) + ::slopfab::vulkan::bytes(norm2) +
             ::slopfab::vulkan::bytes(q_norm) + ::slopfab::vulkan::bytes(k_norm) +
             ::slopfab::vulkan::bytes(adaln_w) + ::slopfab::vulkan::bytes(adaln_b) +
             q.persistent_bytes() + k.persistent_bytes() + v.persistent_bytes() +
             out.persistent_bytes() + fc1.persistent_bytes() + fc2.persistent_bytes() +
             compress_gate.persistent_bytes() + ::slopfab::vulkan::bytes(veda_projection);
    }
  };

  TensorContext* context = nullptr;
  H3BlockConfig config;
  std::unique_ptr<Weights> weights;

  Impl(TensorContext& owner, const H3BlockConfig& c) : context(&owner), config(c) {
  }
};

ExactH3BlockScratch::ExactH3BlockScratch() = default;
ExactH3BlockScratch::~ExactH3BlockScratch() = default;

ExactH3BlockScratch::ExactH3BlockScratch(std::shared_ptr<Impl> p) : impl_(std::move(p)) {
}

ExactH3BlockScratch::ExactH3BlockScratch(ExactH3BlockScratch&&) noexcept = default;
ExactH3BlockScratch& ExactH3BlockScratch::operator=(ExactH3BlockScratch&&) noexcept = default;

ExactH3BlockScratch ExactH3BlockScratch::create(TensorContext& context,
                                                const H3BlockConfig& config) {
  validate_config(config);
  context.require_fp32_vae_normalization();
  context.require_vae_pointwise();
  context.require_h3_attention(config.vsa_tiles ? AttentionMode::kFlash2 : config.attention_mode);
  return ExactH3BlockScratch(std::make_shared<Impl>(context, config));
}

uint64_t ExactH3BlockScratch::reserved_bytes() const noexcept {
  return impl_ ? impl_->reserved() : 0;
}

ExactH3BlockStage::ExactH3BlockStage() = default;
ExactH3BlockStage::~ExactH3BlockStage() = default;

ExactH3BlockStage::ExactH3BlockStage(std::shared_ptr<Impl> p) : impl_(std::move(p)) {
}

ExactH3BlockStage::ExactH3BlockStage(ExactH3BlockStage&&) noexcept = default;
ExactH3BlockStage& ExactH3BlockStage::operator=(ExactH3BlockStage&&) noexcept = default;

ExactH3BlockStage ExactH3BlockStage::create(TensorContext& context, const H3BlockConfig& config) {
  validate_config(config);
  context.require_fp32_vae_normalization();
  context.require_vae_pointwise();
  context.require_h3_attention(config.vsa_tiles ? AttentionMode::kFlash2 : config.attention_mode);
  return ExactH3BlockStage(std::make_shared<Impl>(context, config));
}

void ExactH3BlockStage::validate_checkpoint(const SafeTensors& st, uint32_t layer,
                                            const H3BlockConfig& c) {
  validate_config(c);
  const std::string p = "blocks." + std::to_string(layer) + ".";
  if (bool(st.find(p + "attn.to_gate_compress.weight")) != bool(c.vsa_tiles))
    throw std::runtime_error(
        "Vulkan H3 block: VSA gate weights and tile geometry must be supplied together");
  if (c.vsa_tiles)
    validate_projection_archive(st, p + "attn.to_gate_compress", c.heads * c.head_dim, c.hidden);
  validate_block_archive(st, p, c, true);
}

void ExactH3BlockStage::validate_refiner_checkpoint(const SafeTensors& st, uint32_t layer,
                                                    const H3BlockConfig& c) {
  validate_config(c);
  if (c.vsa_tiles || c.veda)
    throw std::invalid_argument("Vulkan H3 refiner requires dense attention");
  const std::string p = "token_refiner.blocks." + std::to_string(layer) + ".";
  validate_block_archive(st, p, c, false);
}

void ExactH3BlockStage::load(const SafeTensors& st, uint32_t layer) {
  load(st, layer, nullptr);
}

void ExactH3BlockStage::load(const SafeTensors& st, uint32_t layer, H3BF16Slots* slots) {
  if (!impl_)
    throw std::logic_error("Vulkan H3 block: empty stage");
  Impl& s = *impl_;
  const H3BlockConfig& c = s.config;
  const uint32_t inner = c.heads * c.head_dim;
  const std::string p = "blocks." + std::to_string(layer) + ".";
  if (bool(st.find(p + "attn.to_gate_compress.weight")) != bool(c.vsa_tiles))
    throw std::runtime_error(
        "Vulkan H3 block: VSA gate weights and tile geometry must be supplied together");
  if (c.vsa_tiles)
    validate_projection_archive(st, p + "attn.to_gate_compress", inner, c.hidden);
  // Decode every small tensor, including the archive-tail AdaLN tensors,
  // before reserving device memory.  Apart from producing clearer errors,
  // this keeps a late corrupt reload from raising the allocator high-water
  // while the previously loaded weights remain live.
  const std::vector<uint16_t> host_norm1 = bf16_vector(st, p + "norm1.weight", c.hidden);
  const std::vector<uint16_t> host_norm2 = bf16_vector(st, p + "norm2.weight", c.hidden);
  const std::vector<uint16_t> host_q_norm = bf16_vector(st, p + "attn.q_norm.weight", c.head_dim);
  const std::vector<uint16_t> host_k_norm = bf16_vector(st, p + "attn.k_norm.weight", c.head_dim);
  const uint64_t adaln_out =
      checked_product(checked_product(c.modalities, 6, "AdaLN"), c.hidden, "AdaLN");
  const TensorView& aw = st.at(p + "adaln_proj.linear.weight");
  const TensorView& ab = st.at(p + "adaln_proj.linear.bias");
  require_shape(aw, {static_cast<int64_t>(adaln_out),
        c.loras && c.loras->hyperflow() ? 8 : c.adaln_rank}, aw.name);
  require_shape(ab, {static_cast<int64_t>(adaln_out)}, ab.name);
  const std::string adaln = p + "adaln_proj.linear";
  const bool adapted_adaln = c.loras && c.loras->has_adaln(adaln);
  const std::vector<float> wide_w =
      adapted_adaln ? c.loras->merged_adaln_weight(st, adaln) : to_f32(aw);
  const std::vector<float> wide_b =
      adapted_adaln ? c.loras->merged_adaln_bias(st, adaln) : to_f32(ab);
  const std::string qkv = p + "attn.qkv_proj";
  validate_projection_archive(st, qkv, inner, c.hidden, 3 * inner, 0);
  validate_projection_archive(st, qkv, inner, c.hidden, 3 * inner, inner);
  validate_projection_archive(st, qkv, inner, c.hidden, 3 * inner, 2 * inner);
  validate_projection_archive(st, p + "attn.out_proj", c.hidden, inner);
  validate_projection_archive(st, p + "mlp.fc1", 2 * c.ffn, c.hidden);
  validate_projection_archive(st, p + "mlp.fc2", c.hidden, c.ffn);

  auto next = std::make_unique<Impl::Weights>();
  if (c.veda) {
    next->veda_projection = VedaAttentionPlan::upload_projection(*s.context, c.veda->bundle, layer);
    next->layer = static_cast<int>(layer);
  }
  auto upload_bf = [&](const std::vector<uint16_t>& host) {
    DeviceTensor result = s.context->allocate(vector(host.size()), ScalarType::kBFloat16);
    s.context->upload_transient_bytes(result, host.data(), host.size() * 2);
    return result;
  };
  next->norm1 = upload_bf(host_norm1);
  next->norm2 = upload_bf(host_norm2);
  next->q_norm = upload_bf(host_q_norm);
  next->k_norm = upload_bf(host_k_norm);
  next->q = load_projection(*s.context, st, c.loras, c.sequence, qkv, inner, c.hidden, 3 * inner, 0,
                            c.head_dim, slots, 0);
  next->k = load_projection(*s.context, st, c.loras, c.sequence, qkv, inner, c.hidden, 3 * inner,
                            inner, c.head_dim, slots, 1);
  next->v = load_projection(*s.context, st, c.loras, c.sequence, qkv, inner, c.hidden, 3 * inner,
                            2 * inner, c.head_dim, slots, 2);
  next->out =
      load_projection(*s.context, st, c.loras, c.sequence, p + "attn.out_proj", c.hidden, inner,
                      0, 0, c.head_dim, slots, 3);
  next->fc1 =
      load_projection(*s.context, st, c.loras, c.sequence, p + "mlp.fc1", 2 * c.ffn, c.hidden,
                      0, 0, c.head_dim, slots, 4);
  next->fc2 = load_projection(*s.context, st, c.loras, c.sequence, p + "mlp.fc2", c.hidden, c.ffn,
                      0, 0, c.head_dim, slots, 5);
  if (c.vsa_tiles)
    next->compress_gate = load_projection(*s.context, st, c.loras, c.sequence,
                                          p + "attn.to_gate_compress", inner, c.hidden);
  next->adaln_w = s.context->allocate(matrix(adaln_out, c.adaln_rank));
  next->adaln_b = s.context->allocate(vector(adaln_out));
  s.context->upload_transient(next->adaln_w, wide_w.data(), wide_w.size());
  s.context->upload_transient(next->adaln_b, wide_b.data(), wide_b.size());
  s.weights = std::move(next);
}

void ExactH3BlockStage::load_refiner(const SafeTensors& st, uint32_t layer) {
  if (!impl_)
    throw std::logic_error("Vulkan H3 block: empty stage");
  Impl& s = *impl_;
  const H3BlockConfig& c = s.config;
  validate_refiner_checkpoint(st, layer, c);
  const uint32_t inner = c.heads * c.head_dim;
  const std::string p = "token_refiner.blocks." + std::to_string(layer) + ".";
  const std::vector<uint16_t> host_norm1 = bf16_vector(st, p + "norm1.weight", c.hidden);
  const std::vector<uint16_t> host_norm2 = bf16_vector(st, p + "norm2.weight", c.hidden);
  const std::vector<uint16_t> host_q_norm = bf16_vector(st, p + "attn.q_norm.weight", c.head_dim);
  const std::vector<uint16_t> host_k_norm = bf16_vector(st, p + "attn.k_norm.weight", c.head_dim);
  const std::string qkv = p + "attn.qkv_proj";

  auto next = std::make_unique<Impl::Weights>();
  auto upload_bf = [&](const std::vector<uint16_t>& host) {
    DeviceTensor result = s.context->allocate(vector(host.size()), ScalarType::kBFloat16);
    s.context->upload_transient_bytes(result, host.data(), host.size() * 2);
    return result;
  };
  next->norm1 = upload_bf(host_norm1);
  next->norm2 = upload_bf(host_norm2);
  next->q_norm = upload_bf(host_q_norm);
  next->k_norm = upload_bf(host_k_norm);
  next->q = load_projection(*s.context, st, c.loras, c.sequence, qkv, inner, c.hidden, 3 * inner, 0,
                            c.head_dim);
  next->k = load_projection(*s.context, st, c.loras, c.sequence, qkv, inner, c.hidden, 3 * inner,
                            inner, c.head_dim);
  next->v = load_projection(*s.context, st, c.loras, c.sequence, qkv, inner, c.hidden, 3 * inner,
                            2 * inner, c.head_dim);
  next->out =
      load_projection(*s.context, st, c.loras, c.sequence, p + "attn.out_proj", c.hidden, inner);
  next->fc1 =
      load_projection(*s.context, st, c.loras, c.sequence, p + "mlp.fc1", 2 * c.ffn, c.hidden);
  next->fc2 = load_projection(*s.context, st, c.loras, c.sequence, p + "mlp.fc2", c.hidden, c.ffn);

  // Reuse the accepted modulated block implementation without maintaining a
  // second copy of its arithmetic. Zero shift/scale and unit gates reduce its
  // two residual fusions exactly to the refiner's unmodulated residual adds.
  const uint64_t adaln_out =
      checked_product(checked_product(c.modalities, 6, "refiner identity AdaLN"), c.hidden,
                      "refiner identity AdaLN");
  std::vector<float> identity_w(checked_product(adaln_out, c.adaln_rank, "refiner identity weight"),
                                0.0f);
  std::vector<float> identity_b(adaln_out, 0.0f);
  for (uint32_t modality = 0; modality < c.modalities; ++modality) {
    for (uint32_t channel = 0; channel < c.hidden; ++channel) {
      identity_b[(uint64_t(modality) * 6 + 2) * c.hidden + channel] = 1.0f;
      identity_b[(uint64_t(modality) * 6 + 5) * c.hidden + channel] = 1.0f;
    }
  }
  next->adaln_w = s.context->allocate(matrix(adaln_out, c.adaln_rank));
  next->adaln_b = s.context->allocate(vector(adaln_out));
  s.context->upload_transient(next->adaln_w, identity_w.data(), identity_w.size());
  s.context->upload_transient(next->adaln_b, identity_b.data(), identity_b.size());
  s.weights = std::move(next);
}

namespace {
void ensure_transforms(TensorContext& context, const Projection& p, uint32_t rows, DeviceTensor& a,
                       DeviceTensor& b) {
  const bool pre_scale = p.weight.has_pre_quant_scale();
  const bool convrot = p.weight.applies_convrot();
  if ((pre_scale || convrot) && !a)
    a = context.allocate(matrix(rows, p.in), ScalarType::kBFloat16);
  if (is_packed_int8(p.format())) {
    if (!b || b.type() != ScalarType::kFloat32)
      b = context.allocate(matrix(rows, uint64_t(p.in) + 1), ScalarType::kFloat32);
  } else if (pre_scale && convrot && (!b || b.type() != ScalarType::kBFloat16)) {
    b = context.allocate(matrix(rows, p.in), ScalarType::kBFloat16);
  }
}

bool transforms_ready(const Projection& p, const DeviceTensor& a, const DeviceTensor& b) {
  const bool pre_scale = p.weight.has_pre_quant_scale();
  const bool convrot = p.weight.applies_convrot();
  return (!(pre_scale || convrot) || static_cast<bool>(a)) &&
         (!(pre_scale && convrot) || (b && b.type() == ScalarType::kBFloat16)) &&
         (!is_packed_int8(p.format()) || (b && b.type() == ScalarType::kFloat32));
}

DeviceTensor& transformed_input(TensorBatch& batch, Projection& p, DeviceTensor& input,
                                DeviceTensor& a, DeviceTensor& b) {
  DeviceTensor* selected = &input;
  if (p.weight.has_pre_quant_scale()) {
    p.weight.apply_pre_quant_scale(batch, *selected, a);
    selected = &a;
  }
  if (p.weight.applies_convrot()) {
    p.weight.apply_convrot(batch, *selected, selected == &a ? b : a);
    selected = selected == &a ? &b : &a;
  }
  return *selected;
}

void projection(TensorBatch& batch, Projection& p, const DenseGemmPlan& plan,
                StreamedNVFP4WeightCache& cache, DeviceTensor& input, DeviceTensor& output,
                DeviceTensor& transform_a, DeviceTensor& transform_b, uint32_t rows,
                TensorContext& context, LoraScratch& lora) {
  ensure_transforms(context, p, rows, transform_a, transform_b);
  DeviceTensor& source = transformed_input(batch, p, input, transform_a, transform_b);
  const uint32_t tiled_rows = rows / 64 * 64;
  auto record = [&](auto& weight) {
    if (tiled_rows != 0)
      plan.record(batch, source, weight, output, tiled_rows);
    if (tiled_rows != rows)
      plan.record(batch, source, weight, output, rows - tiled_rows, tiled_rows, tiled_rows);
  };
  if (is_packed_int8(p.format())) {
    p.weight.forward_w4a8(batch, source, transform_b, output);
  } else if (p.streamed()) {
    PreparedNVFP4WeightView prepared = cache.prepare(batch, p.weight, plan);
    record(prepared);
  } else if (p.format() == LinearWeightFormat::kBFloat16) {
    record(p.slot ? *p.slot : p.weight.bf16_matrix());
  } else {
    record(p.dense);
  }
  p.lora.record(batch, input, output, rows, lora);
}

uint32_t projection_operators(const Projection& projection, uint32_t rows) {
  if (is_packed_int8(projection.format()))
    return 3u + projection.lora.operators(rows); // ConvRot, quantize, integer GEMM
  return (projection.weight.has_pre_quant_scale() ? 1u : 0u) +
         (projection.weight.applies_convrot() ? 1u : 0u) + (projection.streamed() ? 1u : 0u) +
         (rows >= 64 ? 1u : 0u) + (rows % 64 ? 1u : 0u) + projection.lora.operators(rows);
}

void validate_tap(DeviceTensor* tensor, ScalarType type, const TensorLayout& layout,
                  const char* name, std::vector<DeviceTensorView>& views) {
  if (!tensor)
    return;
  const DeviceTensorView view = tensor->view();
  if (view.type != type || view.layout.rank != layout.rank || view.layout.extent != layout.extent ||
      !view.layout.is_contiguous())
    throw std::invalid_argument(std::string("Vulkan H3 block: invalid ") + name + " tap");
  for (const DeviceTensorView& other : views) {
    if (view.resource == other.resource)
      throw std::invalid_argument("Vulkan H3 block: aliased replay tap");
  }
  views.push_back(view);
}
}

void ExactH3BlockStage::prepare(ExactH3BlockScratch& scratch) const {
  if (!impl_ || !impl_->weights)
    throw std::logic_error("Vulkan H3 block: not loaded");
  if (!scratch.impl_ || scratch.impl_->context != impl_->context)
    throw std::invalid_argument("Vulkan H3 block: incompatible scratch");
  auto& s = *scratch.impl_;
  const H3BlockConfig& a = impl_->config;
  const H3BlockConfig& b = s.config;
  if (a.sequence != b.sequence || a.hidden != b.hidden || a.heads != b.heads ||
      a.head_dim != b.head_dim || a.ffn != b.ffn || a.timesteps != b.timesteps ||
      a.modalities != b.modalities || a.adaln_rank != b.adaln_rank ||
      a.attention_mode != b.attention_mode || a.vsa_tiles != b.vsa_tiles || a.veda != b.veda)
    throw std::invalid_argument("Vulkan H3 block: scratch configuration mismatch");
  const auto& w = *impl_->weights;
  for (const Projection* p : {&w.q, &w.k, &w.v, &w.out, &w.fc1, &w.fc2})
    p->lora.prepare(*s.context, s.lora);
  ensure_transforms(*s.context, w.q, impl_->config.sequence, s.hidden_a, s.hidden_b);
  ensure_transforms(*s.context, w.k, impl_->config.sequence, s.hidden_a, s.hidden_b);
  ensure_transforms(*s.context, w.v, impl_->config.sequence, s.hidden_a, s.hidden_b);
  ensure_transforms(*s.context, w.out, impl_->config.sequence, s.inner_a, s.inner_b);
  ensure_transforms(*s.context, w.fc1, impl_->config.sequence, s.hidden_a, s.hidden_b);
  ensure_transforms(*s.context, w.fc2, impl_->config.sequence, s.ffn_a, s.ffn_b);
  if (a.vsa_tiles) {
    w.compress_gate.lora.prepare(*s.context, s.lora);
    ensure_transforms(*s.context, w.compress_gate, a.sequence, s.hidden_a, s.hidden_b);
  }
}

void ExactH3BlockStage::resize_sequence(uint32_t rows, std::shared_ptr<const dit::VsaTiles> tiles) {
  if (!loaded() || impl_->config.veda || bool(tiles) != bool(impl_->config.vsa_tiles))
    throw std::invalid_argument("Vulkan H3 block: incompatible sequence resize");
  auto next = impl_->config;
  next.sequence = rows;
  next.vsa_tiles = std::move(tiles);
  validate_config(next);
  if (next.vsa_tiles && next.vsa_tiles->row_tiles.size() != rows)
    throw std::invalid_argument("Vulkan H3 block: resized VSA geometry mismatch");
  auto& w = *impl_->weights;
  for (Projection* p : {&w.q, &w.k, &w.v, &w.out, &w.fc1, &w.fc2, &w.compress_gate})
    p->lora.resize_rows(*impl_->context, rows);
  impl_->config = std::move(next);
}

void ExactH3BlockStage::record(TensorBatch& batch, DeviceTensor& tokens, DeviceTensor& selectors,
                               DeviceTensor& code, DeviceTensor& cosine, DeviceTensor& sine,
                               ExactH3BlockScratch& scratch, const H3AttentionRanges* ranges,
                               const H3BlockReplayTaps* taps) const {
  if (!impl_ || !impl_->weights)
    throw std::logic_error("Vulkan H3 block: not loaded");
  if (!scratch.impl_ || scratch.impl_->context != impl_->context)
    throw std::invalid_argument("Vulkan H3 block: incompatible scratch");
  const H3BlockConfig& c = impl_->config;
  auto& s = *scratch.impl_;
  if (s.config.sequence != c.sequence || s.config.hidden != c.hidden || s.config.heads != c.heads ||
      s.config.head_dim != c.head_dim || s.config.ffn != c.ffn ||
      s.config.timesteps != c.timesteps || s.config.modalities != c.modalities ||
      s.config.adaln_rank != c.adaln_rank || s.config.attention_mode != c.attention_mode ||
      s.config.vsa_tiles != c.vsa_tiles || s.config.veda != c.veda)
    throw std::invalid_argument("Vulkan H3 block: scratch configuration mismatch");
  if ((c.vsa_tiles || c.veda) && ranges)
    throw std::invalid_argument("Vulkan sparse attention: frame banding is incompatible");
  const auto tv = tokens.view(), av = selectors.view(), cv = code.view();
  const auto cosv = cosine.view(), sinv = sine.view();
  if (tv.type != ScalarType::kBFloat16 || tv.layout.rank != 2 ||
      tv.layout.extent[0] != c.sequence || tv.layout.extent[1] != c.hidden ||
      av.type != ScalarType::kInt32 || av.layout.rank != 1 || av.layout.extent[0] != c.sequence ||
      cv.type != ScalarType::kFloat32 || cv.layout.rank != 2 ||
      cv.layout.extent[0] != c.timesteps || cv.layout.extent[1] != c.adaln_rank ||
      !tv.layout.is_contiguous() || !av.layout.is_contiguous() || !cv.layout.is_contiguous() ||
      cosv.type != ScalarType::kFloat32 || sinv.type != ScalarType::kFloat32 ||
      cosv.layout.rank != 2 || sinv.layout.rank != 2 || cosv.layout.extent[0] != c.sequence ||
      sinv.layout.extent[0] != c.sequence || cosv.layout.extent[1] != 96 ||
      sinv.layout.extent[1] != 96 || !cosv.layout.is_contiguous() || !sinv.layout.is_contiguous() ||
      cosv.resource == sinv.resource || tv.resource == cosv.resource ||
      tv.resource == sinv.resource || av.resource == tv.resource || cv.resource == tv.resource ||
      (ranges && (ranges->sequence() != c.sequence || !ranges->belongs_to(*impl_->context))))
    throw std::invalid_argument("Vulkan H3 block: invalid activation tensors");
  std::vector<DeviceTensorView> tap_views{tv, av, cv, cosv, sinv};
  if (taps) {
    validate_tap(taps->q, ScalarType::kBFloat16, three(c.sequence, c.heads, c.head_dim), "Q",
                 tap_views);
    validate_tap(taps->k, ScalarType::kBFloat16, three(c.sequence, c.heads, c.head_dim), "K",
                 tap_views);
    validate_tap(taps->v, ScalarType::kBFloat16, three(c.sequence, c.heads, c.head_dim), "V",
                 tap_views);
    validate_tap(taps->attention, ScalarType::kBFloat16, matrix(c.sequence, c.heads * c.head_dim),
                 "attention", tap_views);
    validate_tap(taps->attention_residual, ScalarType::kBFloat16, matrix(c.sequence, c.hidden),
                 "attention residual", tap_views);
    validate_tap(taps->final_residual, ScalarType::kBFloat16, matrix(c.sequence, c.hidden),
                 "final residual", tap_views);
  }
  if (batch.remaining_operator_capacity() < required_operators(taps))
    throw std::logic_error("Vulkan H3 block: insufficient batch capacity");
  auto& w = *impl_->weights;
  if (!transforms_ready(w.q, s.hidden_a, s.hidden_b) ||
      !transforms_ready(w.k, s.hidden_a, s.hidden_b) ||
      !transforms_ready(w.v, s.hidden_a, s.hidden_b) ||
      !transforms_ready(w.out, s.inner_a, s.inner_b) ||
      !transforms_ready(w.fc1, s.hidden_a, s.hidden_b) ||
      !transforms_ready(w.fc2, s.ffn_a, s.ffn_b) ||
      (c.vsa_tiles && !transforms_ready(w.compress_gate, s.hidden_a, s.hidden_b)))
    throw std::logic_error("Vulkan H3 block: transformed-weight scratch is not prepared");
  batch.dit_expand_adaln(w.adaln_w, w.adaln_b, code, s.modulation, c.modalities, 6, c.hidden);
  std::array<TensorUpload, 6> uploads;
  uint32_t count = 0;
  for (auto* p : {&w.q, &w.k, &w.v, &w.out, &w.fc1, &w.fc2})
    if (p->slot)
      uploads[count++] = {p->slot.get(), p->mapped.get(), bytes(*p->slot)};
  if (count) {
    // Finish all reads from the preceding block before recycling its matrices.
    batch.submit().wait();
    s.context->upload_batch(uploads.data(), count);
    batch = s.context->begin_batch();
  }
  batch.rms_norm_modulate_bf16_table(tokens, w.norm1, s.modulation, s.modulation_rows, 1, 0,
                                     selectors, s.normed, c.epsilon);
  projection(batch, w.q, s.q_plan, s.cache, s.normed, s.q, s.hidden_a, s.hidden_b, c.sequence,
             *s.context, s.lora);
  projection(batch, w.k, s.k_plan, s.cache, s.normed, s.k, s.hidden_a, s.hidden_b, c.sequence,
             *s.context, s.lora);
  projection(batch, w.v, s.v_plan, s.cache, s.normed, s.v, s.hidden_a, s.hidden_b, c.sequence,
             *s.context, s.lora);
  batch.rms_norm_heads_bf16(s.q, w.q_norm, s.q, c.heads, c.head_dim, c.epsilon);
  batch.rms_norm_heads_bf16(s.k, w.k_norm, s.k, c.heads, c.head_dim, c.epsilon);
  batch.rope_h3_bf16(s.q, cosine, sine);
  batch.rope_h3_bf16(s.k, cosine, sine);
  if (taps) {
    if (taps->q)
      batch.copy(s.q, *taps->q);
    if (taps->k)
      batch.copy(s.k, *taps->k);
    if (taps->v)
      batch.copy(s.v, *taps->v);
  }
  if (c.vsa_tiles) {
    s.vsa_plan.record(batch, s.q, s.k, s.v, s.attention);
    projection(batch, w.compress_gate, s.q_plan, s.cache, s.normed, s.compress_gate, s.hidden_a,
               s.hidden_b, c.sequence, *s.context, s.lora);
    s.vsa_plan.add_compression(batch, s.compress_gate, s.attention);
  } else if (c.veda && c.veda->options.active(c.veda->step, w.layer)) {
    s.veda_plan.record(batch, w.layer, w.veda_projection, s.q, s.k, s.v, s.attention);
  } else {
    s.attention_plan.record(batch, s.q, s.k, s.v, s.attention, ranges);
  }
  if (taps && taps->attention)
    batch.copy(s.attention, *taps->attention);
  projection(batch, w.out, s.out_plan, s.cache, s.attention, s.branch, s.inner_a, s.inner_b,
             c.sequence, *s.context, s.lora);
  batch.dit_add_gated_bf16_table(tokens, s.branch, s.modulation, s.modulation_rows, 2, selectors);
  if (taps && taps->attention_residual)
    batch.copy(tokens, *taps->attention_residual);
  batch.rms_norm_modulate_bf16_table(tokens, w.norm2, s.modulation, s.modulation_rows, 4, 3,
                                     selectors, s.normed, c.epsilon);
  projection(batch, w.fc1, s.fc1_plan, s.cache, s.normed, s.fused, s.hidden_a, s.hidden_b,
             c.sequence, *s.context, s.lora);
  batch.dit_swiglu_bf16(s.fused, s.activation);
  projection(batch, w.fc2, s.fc2_plan, s.cache, s.activation, s.branch, s.ffn_a, s.ffn_b,
             c.sequence, *s.context, s.lora);
  batch.dit_add_gated_bf16_table(tokens, s.branch, s.modulation, s.modulation_rows, 5, selectors);
  if (taps && taps->final_residual)
    batch.copy(tokens, *taps->final_residual);
}

uint32_t ExactH3BlockStage::required_operators(const H3BlockReplayTaps* taps) const {
  if (!impl_ || !impl_->weights)
    throw std::logic_error("Vulkan H3 block: not loaded");
  const auto& w = *impl_->weights;
  uint32_t count = 11 + projection_operators(w.q, impl_->config.sequence) +
                   projection_operators(w.k, impl_->config.sequence) +
                   projection_operators(w.v, impl_->config.sequence) +
                   projection_operators(w.out, impl_->config.sequence) +
                   projection_operators(w.fc1, impl_->config.sequence) +
                   projection_operators(w.fc2, impl_->config.sequence);
  if (impl_->config.vsa_tiles)
    count += 3 + projection_operators(w.compress_gate, impl_->config.sequence);
  if (impl_->config.veda)
    count += impl_->config.heads - 1;
  if (taps) {
    count += taps->q != nullptr;
    count += taps->k != nullptr;
    count += taps->v != nullptr;
    count += taps->attention != nullptr;
    count += taps->attention_residual != nullptr;
    count += taps->final_residual != nullptr;
  }
  return count;
}

void ExactH3BlockStage::unload() noexcept {
  if (impl_)
    impl_->weights.reset();
}

bool ExactH3BlockStage::loaded() const noexcept {
  return impl_ && impl_->weights;
}

const H3BlockConfig& ExactH3BlockStage::config() const noexcept {
  return impl_->config;
}

uint64_t ExactH3BlockStage::persistent_bytes() const noexcept {
  return impl_ && impl_->weights ? impl_->weights->bytes() : 0;
}

uint64_t ExactH3BlockStage::peak_device_bytes(const ExactH3BlockScratch& scratch) const noexcept {
  return persistent_bytes() + scratch.reserved_bytes();
}

} // namespace slopfab::vulkan
