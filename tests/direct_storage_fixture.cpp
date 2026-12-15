#include "../src/core/direct_storage.h"
#include <cstdio>

// Exercise the lazy runtime loader without requiring a GPU or a D3D12 device.
int main() {
  slopfab::SafeTensors checkpoint;
  checkpoint.open("checkpoint.safetensors");
  std::puts(slopfab::storage::enabled(checkpoint) ? "enabled" : "staged");
}
