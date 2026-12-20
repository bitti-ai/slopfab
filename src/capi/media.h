#pragma once
#include "internal.h"

namespace slopfab::capi {
struct MediaCancelled {};

struct MediaProgress {
  slopfab_media_progress_fn fn;
  void* user;

  void operator()(const char* stage, double fraction = -1) const {
    if (fn && !fn(stage, fraction, user))
      throw MediaCancelled{};
  }
};

// Model calls share generation's device state. CPU-only PCM operations can
// run independently. Keep the claim through unwinding and callback errors.
template<class F> int media_call(bool uses_model, F body) {
  return guarded([&] {
    if (uses_model && g_generation_active.exchange(true))
      return fail(SLOPFAB_ERR_BUSY, "a generation is already running in this process");
    struct Release {
      bool held;
      ~Release() {
        if (held) g_generation_active.store(false);
      }
    } release{uses_model};
    try {
      body();
      return SLOPFAB_OK;
    } catch (const MediaCancelled&) {
      return fail(SLOPFAB_ERR_CANCELLED, "media operation cancelled");
    } catch (const std::invalid_argument& e) {
      return fail(SLOPFAB_ERR_INVALID_ARGUMENT, e.what());
    }
  });
}

inline void require_media(bool condition, const char* message) {
  if (!condition)
    throw std::invalid_argument(message);
}
} // namespace slopfab::capi
