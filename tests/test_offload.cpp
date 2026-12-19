#include "harness.h"
#include "../src/core/memory_budget.h"
#include "../src/dit/layer_prediction.h"
#include "slopfab/dit/offload.h"

SLOPFAB_TEST(debug_memory_limits_parse_positive_mib) {
  using slopfab::memory::parse_limit;
  CHECK(parse_limit("test", nullptr) == 0);
  CHECK(parse_limit("test", "6144") == (size_t(6) << 30));
  CHECK(parse_limit("test", "16384") == (size_t(16) << 30));
  for (const char* bad : {"", "0", "-1", "1.5", "16GB", " 6", "18446744073709551615"}) {
    bool rejected = false;
    try {
      parse_limit("test", bad);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    CHECK(rejected);
  }
}

SLOPFAB_TEST(debug_memory_limits_account_for_usage_and_physical_pressure) {
  using slopfab::memory::remaining;
  CHECK(remaining(24, 8, 0) == 24);
  CHECK(remaining(24, 8, 16) == 8);
  CHECK(remaining(24, 8, 8) == 0);
  CHECK(remaining(24, 8, 6) == 0);
  CHECK(remaining(3, 5, 16) == 3);
  CHECK(remaining(24, 8, 64) == 24);
}

SLOPFAB_TEST(block_offload_budget_includes_transfer_buffers) {
  using slopfab::dit::plan_block_offload;
  auto p = plan_block_offload({100, 100, 100, 100, 100}, 50, 550);
  CHECK(p.count == 0);
  CHECK(p.device_bytes == 550);
  p = plan_block_offload({100, 100, 100, 100, 100}, 50, 450);
  CHECK(p.first == 2);
  CHECK(p.count == 3);
  CHECK(p.device_bytes == 450);
  CHECK(p.host_bytes == 300);
  p = plan_block_offload({20, 60, 30, 100}, 10, 250, 3);
  CHECK(p.first == 1);
  CHECK(p.slot_bytes == 100);
  CHECK(p.device_bytes == 230);
  CHECK(slopfab::test::throws([] {
    plan_block_offload({100, 100}, 50, 249);
  }));
  CHECK(slopfab::test::throws([] {
    plan_block_offload({100}, 0, 1000, 2);
  }));
  p = plan_block_offload({}, 50, 50);
  CHECK(p.count == 0);
  CHECK(p.device_bytes == 50);
}

SLOPFAB_TEST(layer_imports_fit_the_remaining_vram_after_residency) {
  using slopfab::dit::LayerImports;
  using slopfab::dit::plan_layer_imports;
  // The resident weights fit, but importing them would exceed the cap.
  CHECK(plan_layer_imports(100, 0, 99) == LayerImports::None);
  CHECK(plan_layer_imports(100, 0, 100) == LayerImports::All);
  // Reserve the reusable FIFO imports first, including on an exact fit.
  CHECK(plan_layer_imports(100, 40, 39) == LayerImports::None);
  CHECK(plan_layer_imports(100, 40, 40) == LayerImports::Slots);
  CHECK(plan_layer_imports(100, 40, 139) == LayerImports::Slots);
  CHECK(plan_layer_imports(100, 40, 140) == LayerImports::All);
  CHECK(plan_layer_imports(0, 40, 40) == LayerImports::All);
  CHECK(plan_layer_imports(SIZE_MAX, 1, SIZE_MAX) == LayerImports::Slots);
}

SLOPFAB_TEST(layer_model_learns_cache_branch_and_resets_history) {
  slopfab::dit::LayerPredictor model(6);
  CHECK(model.predict() == 0);
  for (size_t i = 0; i < 6; ++i) {
    CHECK(model.predict() == i);
    model.observe(i, false);
  }
  for (int i = 0; i < 5; ++i) {
    model.begin_pass();
    model.observe(1, true);
    model.observe(5, true);
  }
  model.begin_pass();
  model.observe(1, true);
  CHECK(model.predict() == 5);
  model.begin_pass();
  model.observe(1, false);
  CHECK(model.predict() == 2);
  CHECK(slopfab::test::throws([] { slopfab::dit::LayerPredictor(6).observe(6, false); }));
}

SLOPFAB_TEST(layer_fifo_replaces_oldest_and_recovers_from_failed_speculation) {
  using slopfab::dit::LayerFifo;
  LayerFifo fifo(2);
  int uploads = 0;
  auto upload = [&](size_t) { ++uploads; };
  CHECK(fifo.ensure(4, upload) == 0);
  CHECK(fifo.ensure(5, upload) == 1);
  CHECK(fifo.ensure(4, upload) == 0);
  CHECK(uploads == 2);
  CHECK(fifo.ensure(9, upload) == 0);
  CHECK(fifo.find(4) == LayerFifo::missing);
  bool failed = false;
  try {
    fifo.ensure(10, [](size_t) { throw std::runtime_error("upload failed"); });
  } catch (const std::runtime_error&) {
    failed = true;
  }
  CHECK(failed);
  CHECK(fifo.find(5) == LayerFifo::missing);
  CHECK(fifo.find(10) == LayerFifo::missing);
  CHECK(fifo.ensure(6, upload) == 1);
  CHECK(fifo.find(9) == 0);
}

SLOPFAB_TEST(layer_slots_recycle_previous_reader_after_a_hit) {
  slopfab::dit::LayerFifo slots(2);
  auto upload = [](size_t) {};
  CHECK(slots.ensure(0, upload) == 0);
  slots.reading(0);
  CHECK(slots.ensure(1, upload) == 1);
  slots.reading(1);
  CHECK(slots.ensure(0, upload) == 0);
  slots.reading(0);
  CHECK(slots.ensure(2, upload) == 1);
  CHECK(slots.find(0) == 0);
  CHECK(slots.ensure(3, upload) == 0);
}

SLOPFAB_TEST(layer_memory_budget_reserves_headroom) {
  using slopfab::dit::fits_layer_ram;
  constexpr size_t gib = size_t(1) << 30;
  CHECK(!fits_layer_ram(1, 0));
  CHECK(!fits_layer_ram(gib, gib));
  CHECK(fits_layer_ram(gib, 2 * gib));
  CHECK(fits_layer_ram(8 * gib, 10 * gib));
  CHECK(!fits_layer_ram(8 * gib + 1, 10 * gib));
}

SLOPFAB_TEST(layer_model_distinguishes_successors_using_two_tokens) {
  slopfab::dit::LayerPredictor model(8);
  for (int pass = 0; pass < 24; ++pass) {
    model.begin_pass();
    model.observe(pass % 2, false);
    model.observe(3, false);
    model.observe(pass % 2 ? 7 : 5, false);
  }
  for (size_t first : {0, 1}) {
    model.begin_pass();
    model.observe(first, false);
    model.observe(3, false);
    CHECK(model.predict() == (first ? 7 : 5));
  }
}

SLOPFAB_TEST(layer_model_keeps_dense_passes_sequential) {
  slopfab::dit::LayerPredictor model(50);
  for (int pass = 0; pass < 50; ++pass) {
    model.begin_pass();
    for (size_t layer = 0; layer < 50; ++layer) {
      CHECK(model.predict() == layer);
      model.observe(layer, false);
    }
  }
}
