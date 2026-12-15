# Optional Windows x64 SDK. Embed its runtime and load it on demand.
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

enable_language(RC)
set(ds_bin "${ds_root}/native/bin/x64")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${ds_bin}/dstorage.dll" "${ds_bin}/dstoragecore.dll")
file(SHA256 "${ds_bin}/dstorage.dll" ds_hash)
file(SHA256 "${ds_bin}/dstoragecore.dll" ds_core_hash)
string(SHA256 ds_key "${ds_hash}${ds_core_hash}")
string(SUBSTRING "${ds_key}" 0 24 ds_key)
target_compile_definitions(slopfab_directstorage PRIVATE SLOPFAB_DS_CACHE_KEY="${ds_key}")
configure_file(src/slopfab_directstorage.rc.in generated/slopfab_directstorage.rc @ONLY)
# Propagate the resource to each final executable or DLL, through static backends.
target_sources(slopfab_directstorage INTERFACE
  "$<$<NOT:$<STREQUAL:$<TARGET_PROPERTY:TYPE>,STATIC_LIBRARY>>:${CMAKE_CURRENT_BINARY_DIR}/generated/slopfab_directstorage.rc>")
foreach(backend IN ITEMS slopfab_cuda slopfab_vulkan)
  if(TARGET ${backend})
    target_link_libraries(${backend} PUBLIC slopfab_directstorage)
  endif()
endforeach()
