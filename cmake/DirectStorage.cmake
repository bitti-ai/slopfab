# Optional Windows x64 SDK. The DLLs are loaded on demand, so a missing
# redistributable never prevents the CLI or C API from starting.
option(SLOPFAB_ENABLE_DIRECTSTORAGE "Enable Windows DirectStorage weight loading" ON)
if(NOT SLOPFAB_ENABLE_DIRECTSTORAGE OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR
   CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|aarch64")
  return()
endif()

set(SLOPFAB_DIRECTSTORAGE_ROOT "" CACHE PATH "Extracted Microsoft.Direct3D.DirectStorage 1.4 SDK")
set(ds_root "${SLOPFAB_DIRECTSTORAGE_ROOT}")
if(NOT ds_root)
  set(ds_root "${CMAKE_BINARY_DIR}/_deps/directstorage-1.4.0")
  if(NOT EXISTS "${ds_root}/native/include/dstorage.h")
    set(package "${ds_root}.zip")
    file(DOWNLOAD
      "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.directstorage/1.4.0/microsoft.direct3d.directstorage.1.4.0.nupkg"
      "${package}" TLS_VERIFY ON STATUS result TIMEOUT 30)
    list(GET result 0 status)
    if(NOT status EQUAL 0)
      message(WARNING "DirectStorage SDK unavailable (${result}). Building with staged uploads.")
      return()
    endif()
    file(SHA256 "${package}" checksum)
    if(NOT checksum STREQUAL "0838e7f71b14acfbd1ac7ecc5e943f6c95e4f4e679e8a67f8ff6e7c102414321")
      message(FATAL_ERROR "Unexpected DirectStorage SDK checksum")
    endif()
    file(ARCHIVE_EXTRACT INPUT "${package}" DESTINATION "${ds_root}")
  endif()
endif()

set(SLOPFAB_WITH_DIRECTSTORAGE ON)
add_library(slopfab_directstorage STATIC src/core/direct_storage.cpp)
target_include_directories(slopfab_directstorage PRIVATE include "${ds_root}/native/include")
target_link_libraries(slopfab_directstorage PRIVATE d3d12 dxgi)
set_source_files_properties(src/dit/direct_storage.cpp src/vulkan/direct_storage.cpp
  src/vulkan/runtime.cpp PROPERTIES
  COMPILE_DEFINITIONS SLOPFAB_WITH_DIRECTSTORAGE=1)
set(ds_runtime "${ds_root}/native/bin/x64/dstorage.dll" "${ds_root}/native/bin/x64/dstoragecore.dll")
add_custom_target(slopfab_directstorage_runtime
  COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:slopfab_directstorage>"
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ds_runtime} "$<TARGET_FILE_DIR:slopfab_directstorage>"
  VERBATIM)
add_dependencies(slopfab_directstorage slopfab_directstorage_runtime)
foreach(backend IN ITEMS slopfab_cuda slopfab_vulkan)
  if(TARGET ${backend})
    target_link_libraries(${backend} PRIVATE slopfab_directstorage)
  endif()
endforeach()
