# Native HTDemucs; no Python, LibTorch or pickle deserialization at runtime.
add_library(slopfab_demucs STATIC src/demucs/model.cpp src/demucs/spectral.cpp
  src/demucs/separate.cpp src/demucs/gpu.cpp)
target_link_libraries(slopfab_demucs PUBLIC slopfab_core)
if(TARGET slopfab_cuda)
  target_sources(slopfab_cuda PRIVATE src/demucs/cuda.cu)
  target_link_libraries(slopfab_demucs PRIVATE slopfab_cuda)
endif()
if(MSVC)
  target_compile_options(slopfab_demucs PRIVATE /W4 /utf-8 /EHsc)
else()
  target_compile_options(slopfab_demucs PRIVATE -Wall -Wextra)
endif()
