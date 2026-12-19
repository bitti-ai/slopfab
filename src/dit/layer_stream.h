#pragma once

#include "direct_storage.h"
#include "layer_prediction.h"
#include "weight_uploader.h"
#include <atomic>
#include <functional>
#include <map>

namespace slopfab::dit {

bool prefer_layer_ram(size_t bytes);

// Synchronous fallback for a standalone tensor outside a named layer stack.
void upload_weight(const SafeTensors& checkpoint, void* dst, const void* src, size_t bytes);

struct LayerRange {
  const void* source;
  size_t offset, bytes;
  // Only checkpoint bytes can be submitted to DirectStorage.
  bool mapped;
  // Converted records have no direct file representation. Produce one
  // record at a time on a miss, or directly into the layer's RAM cache.
  std::function<void(void*)> convert = {};
  // The slot includes space for FP32, but the file transfer stays 16-bit.
  DType widen = DType::kUnknown;
};

struct LayerPlan {
  // Permanent, disjoint slices for a prefix. The remaining layers share slots.
  std::vector<size_t> retained;
  // The byte budget may cover only some of the evictable layers.
  size_t ram_budget = 0;
  bool use_ram = false; // All transfers fit, so no DirectStorage heap is needed.
  void plan_ram(size_t bytes);
  bool resizable = false;
  bool single_pass = false;
  // VRAM left after weights, transfer slots and the compute reserve.
  size_t import_headroom = SIZE_MAX;
};

// Shared CUDA layer scheduler. One thread owns scheduling at a time.
// A producer may own an ascending encoder pass or a fully resident upload.
// Enqueue the layer's compute before calling predict_next so a refill
// always has a recorded completion event for the previous reader.
class LayerStream {
public:
  LayerStream(cudaStream_t compute, const SafeTensors& checkpoint, size_t count, size_t slot_bytes,
              bool pinned, const char* name, const LayerPlan& plan = {});
  ~LayerStream();

  void begin_pass(bool reuse = false, size_t skip_begin = 0, size_t skip_end = 0);
  // For a one-shot encoder visiting every layer in ascending order.
  void begin_sequential_pass();
  // An explicit successor bypasses prediction. It is staged only after the
  // active layer is consumed, so it cannot evict a slot still being read.
  uint8_t* acquire(size_t layer, size_t next = LayerFifo::missing);
  void predict_next(size_t layer);

  // The resident heap is independent of the FIFO and pinned host cache.
  void release_resident(size_t bytes);
  void resize(const SafeTensors& checkpoint, const std::vector<size_t>& sizes, size_t retained,
              size_t slot_bytes, size_t host_bytes);

  bool using_direct_storage() const {
    return direct_;
  }

  size_t device_bytes() const {
    const size_t retained = independent_ ? offsets_[prefix_.size()]
                                         : (resident_.arena || resident_.buffer.get() ? offsets_.back() : 0);
    return retained + slots_ * slot_bytes_;
  }

  size_t uploads() const;

  size_t host_bytes() const {
    return host_bytes_;
  }

  std::vector<std::vector<LayerRange>> ranges;

private:
  friend class LayerWeights;
  struct Slot {
    std::unique_ptr<DirectStorageArena> arena;
    cuda::DeviceBuffer<uint8_t> buffer;
    cudaEvent_t ready = nullptr;
    cudaEvent_t consumed = nullptr;

    ~Slot();

    uint8_t* data() {
      return arena ? arena->data() : buffer.get();
    }
  };

  void reserve_prefix(const SafeTensors& checkpoint);
  void reserve_slot(Slot& slot, const SafeTensors& checkpoint, size_t bytes,
                    bool allow_direct = true);
  void prefetch(size_t layer);
  Slot& ensure(size_t layer);
  void upload(size_t layer, Slot& slot);
  void start_read_ahead();
  void pack_layer(size_t layer, size_t extent);

  const char* name_;
  size_t slots_, slot_bytes_;
  bool pinned_, use_ram_, single_pass_, direct_ = false, reuse_ = false;
  size_t skip_begin_ = 0, skip_end_ = 0;
  size_t successor_ = LayerFifo::missing;
  size_t predictions_ = 0, hits_ = 0, predicted_ = LayerFifo::missing;
  LayerPredictor model_;
  LayerFifo fifo_;
  std::vector<size_t> offsets_{0};
  std::vector<bool> loaded_;
  size_t uploads_ = 0, ram_budget_;
  std::atomic<size_t> host_bytes_{0};
  std::vector<cuda::PinnedBuffer<uint8_t>> host_;
  std::shared_ptr<const void> mapping_;
  size_t mapping_bytes_ = 0;
  std::vector<std::shared_ptr<void>> read_files_;
  void fill_stage(void* dst, const void* src, size_t bytes) const;
  cudaStream_t compute_;
  cuda::Stream copy_;
  // CUDA allocations can shrink one layer at a time. DirectStorage uses
  // a single shared heap to avoid a device and queue per layer.
  bool independent_ = false;
  std::vector<std::unique_ptr<Slot>> prefix_;
  Slot resident_, slot_[2];
  Slot* active_ = nullptr;
  Uploader uploader_;
  cuda::DeviceBuffer<uint16_t> widen_scratch_;
  struct Sequential;
  struct ReadAhead;
  std::unique_ptr<ReadAhead> read_ahead_;
  std::unique_ptr<Sequential> sequential_;
};

// Named slices for checkpoint readers whose kernels bind weights by key.
// Only the acquired layer is addressable, even on a fully resident pass.
class LayerWeights {
public:
  explicit LayerWeights(size_t count);
  ~LayerWeights();

  void add(size_t layer, const std::string& key, const void* src, size_t bytes,
           std::function<void(void*)> convert = {});
  void add_float(size_t layer, const std::string& key, const TensorView& tensor);
  // An early reservation may decline without allocating. The normal pass
  // then plans offload with the actual activation footprint.
  bool reserve(const SafeTensors& file, cudaStream_t compute, const char* label,
               size_t limit = size_t(-1), size_t extra = 0, bool single_pass = false,
               bool early = false, size_t compute_reserve = size_t(-1));
  // Launch only before the first traversal of a fixed, fully resident stack.
  // An acquisition waits for its own layer. FIFO and DirectStorage use the
  // ordinary scheduler, which can evict or replace their backing allocations.
  void prefetch_resident();
  bool prefetched() const { return bool(producer_); }
  bool cache_dense() const { return cache_dense_; }
  size_t device_bytes() const { return stream_->device_bytes(); }
  void begin_pass(bool sequential = false);
  void acquire(size_t layer, size_t next = LayerFifo::missing);
  const void* find(const std::string& key) const;
  void finish();

private:
  struct Slice {
    size_t layer, offset;
  };

  std::map<std::string, Slice> slices_;
  std::vector<size_t> sizes_;
  std::vector<std::vector<LayerRange>> ranges_;
  std::vector<std::vector<uint8_t>> owned_;
  std::unique_ptr<LayerStream> stream_;
  struct Producer;
  std::unique_ptr<Producer> producer_;
  bool cache_dense_ = false;
  size_t current_ = LayerFifo::missing;
  uint8_t* base_ = nullptr;
};

} // namespace slopfab::dit
