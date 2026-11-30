// A plain thread fan-out for the latent pack codec.
#pragma once

#include <algorithm>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace slopfab::latent_pack {

// Runs fn(i) for every i in [0, count) on a few threads and rethrows a failure.
// Results must not depend on the order or on the number of threads.
template <typename Fn> void parallel_for(int count, const Fn& fn) {
  const int workers = std::max(1, std::min({count, int(std::thread::hardware_concurrency()), 16}));
  if (workers == 1) {
    for (int i = 0; i < count; ++i)
      fn(i);
    return;
  }
  std::exception_ptr failure;
  std::mutex guard;
  std::vector<std::thread> threads;
  for (int t = 0; t < workers; ++t)
    threads.emplace_back([&, t] {
      try {
        for (int i = t; i < count; i += workers)
          fn(i);
      } catch (...) {
        std::lock_guard<std::mutex> lock(guard);
        failure = std::current_exception();
      }
    });
  for (auto& thread : threads)
    thread.join();
  if (failure)
    std::rethrow_exception(failure);
}

} // namespace slopfab::latent_pack
