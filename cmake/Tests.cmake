# --- tests ------------------------------------------------------------------
if(SLOPFAB_BUILD_TESTS)
  enable_testing()
  add_executable(slopfab_syncnet_tests tests/test_syncnet.cpp)
  target_link_libraries(slopfab_syncnet_tests PRIVATE slopfab_syncnet)
  add_test(NAME syncnet COMMAND slopfab_syncnet_tests)
  set_tests_properties(syncnet PROPERTIES LABELS synthetic TIMEOUT 60)
  add_executable(slopfab_reference_decode_tests tests/test_reference_decode.cpp
    src/cli/reference_decode.cpp src/cli/native_media.cpp)
  target_link_libraries(slopfab_reference_decode_tests PRIVATE slopfab_core)
  add_test(NAME reference_decode COMMAND slopfab_reference_decode_tests)
  set_tests_properties(reference_decode PROPERTIES LABELS synthetic TIMEOUT 30)
  add_executable(slopfab_demucs_tests tests/test_demucs.cpp)
  target_link_libraries(slopfab_demucs_tests PRIVATE slopfab_demucs)
  add_test(NAME demucs COMMAND slopfab_demucs_tests)
  set_tests_properties(demucs PROPERTIES LABELS synthetic TIMEOUT 60)
  add_executable(slopfab_whisper_tests tests/test_whisper.cpp)
  target_link_libraries(slopfab_whisper_tests PRIVATE slopfab_whisper)
  if(MSVC)
    target_compile_options(slopfab_whisper_tests PRIVATE /utf-8)
  endif()
  add_test(NAME whisper COMMAND slopfab_whisper_tests)
  set_tests_properties(whisper PROPERTIES LABELS synthetic TIMEOUT 60)
  add_executable(slopfab_sheetsage_tests tests/test_sheetsage.cpp)
  target_link_libraries(slopfab_sheetsage_tests PRIVATE slopfab_whisper)
  add_test(NAME sheetsage COMMAND slopfab_sheetsage_tests)
  set_tests_properties(sheetsage PROPERTIES LABELS synthetic TIMEOUT 60)
  find_package(Threads REQUIRED)
  add_executable(slopfab_media_pipeline_tests tests/harness.cpp tests/test_media_pipeline.cpp
    src/cli/pipe_process.cpp)
  target_link_libraries(slopfab_media_pipeline_tests PRIVATE Threads::Threads)
  target_include_directories(slopfab_media_pipeline_tests PRIVATE include)
  add_test(NAME media_pipeline COMMAND slopfab_media_pipeline_tests)
  set_tests_properties(media_pipeline PROPERTIES LABELS synthetic TIMEOUT 30)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    if(SLOPFAB_WITH_DIRECTSTORAGE)
      add_executable(slopfab_directstorage_fixture tests/direct_storage_fixture.cpp)
      target_link_libraries(slopfab_directstorage_fixture PRIVATE slopfab_directstorage slopfab_core)
      add_test(NAME directstorage_runtime COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_direct_storage_runtime.py"
        "$<TARGET_FILE:slopfab_directstorage_fixture>" "${ds_bin}")
      set_tests_properties(directstorage_runtime PROPERTIES LABELS synthetic TIMEOUT 30)
    endif()
    add_test(NAME ideogram_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ideogram_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(ideogram_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_executable(slopfab_update_fixture tests/update_fixture.cpp)
    target_link_libraries(slopfab_update_fixture PRIVATE slopfab_update_package)
    add_test(NAME update_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_update.py"
      "$<TARGET_FILE:slopfab_update_fixture>" "$<TARGET_FILE:slopfab>")
    set_tests_properties(update_cli PROPERTIES LABELS synthetic TIMEOUT 120)
    add_test(NAME media_commands_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_media_commands_cli.py" "$<TARGET_FILE:slopfab>")
    add_test(NAME syncnet_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_syncnet_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(media_commands_cli syncnet_cli PROPERTIES LABELS synthetic TIMEOUT 90)
    add_test(NAME ph3_image_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ph3_image_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(ph3_image_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME h3_image_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_h3_image_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(h3_image_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME download_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_download_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(download_cli PROPERTIES LABELS synthetic TIMEOUT 120)
    add_test(NAME driving_audio_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_driving_audio_cli.py" "$<TARGET_FILE:slopfab>")
    add_test(NAME remake_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_remake_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(remake_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME regenerate_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_regenerate_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(regenerate_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    set_tests_properties(driving_audio_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME separate_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_separate_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(separate_cli PROPERTIES LABELS synthetic TIMEOUT 90)
    add_executable(slopfab_remote_ssh_fixture tests/remote_ssh_fixture.cpp)
    add_test(NAME remote_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_remote_cli.py" "$<TARGET_FILE:slopfab>"
      "$<TARGET_FILE:slopfab_remote_ssh_fixture>")
    set_tests_properties(remote_cli PROPERTIES LABELS synthetic TIMEOUT 120)
    add_test(NAME package_bundle COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tools/test_package_bundle.py")
    set_tests_properties(package_bundle PROPERTIES LABELS synthetic TIMEOUT 30)
    add_test(NAME mastering_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mastering_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(mastering_cli PROPERTIES LABELS synthetic TIMEOUT 90)
    add_test(NAME tts_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tts_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(tts_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME transcribe_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_transcribe_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(transcribe_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME frames_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_frames_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(frames_cli PROPERTIES LABELS synthetic TIMEOUT 120)
    add_test(NAME motions_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_motions_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(motions_cli PROPERTIES LABELS synthetic TIMEOUT 120)
    add_test(NAME scripting_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_scripting_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(scripting_cli PROPERTIES LABELS synthetic TIMEOUT 90)
    add_test(NAME prompting_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_prompting_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(prompting_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME agent_instructions_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_agent_instructions_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(agent_instructions_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME projects_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_projects_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(projects_cli PROPERTIES LABELS synthetic TIMEOUT 90)
    add_test(NAME clipproj_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_clipproj_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(clipproj_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME mods_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mods_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(mods_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME settings_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_settings_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(settings_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME agent_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_agent_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(agent_cli PROPERTIES LABELS synthetic TIMEOUT 90)
    add_test(NAME lcs_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_lcs_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(lcs_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME spirv_float_controls COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_spirv_float_controls.py")
    set_tests_properties(spirv_float_controls PROPERTIES LABELS synthetic TIMEOUT 30)
    add_test(NAME music_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_music_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(music_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME krea_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_krea_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(krea_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME moss_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_moss_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(moss_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME conditioning_assets_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_assets_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(conditioning_assets_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME audio_steps_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_audio_steps_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(audio_steps_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME sampler_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_sampler_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(sampler_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME continuation_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_continuation_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(continuation_cli PROPERTIES LABELS synthetic TIMEOUT 60)
    add_test(NAME latent_pack_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_latent_pack_cli.py" "$<TARGET_FILE:slopfab>")
    set_tests_properties(latent_pack_cli PROPERTIES LABELS synthetic TIMEOUT 120)
  endif()
  # CLI syntax tests must not discover the developer's installed checkpoints.
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/cli-test-config.json"
    "{\"schema_version\":1,\"weights_directory\":\"${CMAKE_CURRENT_BINARY_DIR}/no-test-weights\"}")
  if(Python3_Interpreter_FOUND)
    foreach(cli_test lcs_cli music_cli krea_cli moss_cli conditioning_assets_cli audio_steps_cli sampler_cli continuation_cli)
      set_tests_properties(${cli_test} PROPERTIES
        ENVIRONMENT "SLOPFAB_CONFIG=${CMAKE_CURRENT_BINARY_DIR}/cli-test-config.json")
    endforeach()
  endif()
  slopfab_add_tokenizer_tests()
  if(TARGET slopfab_vulkan)
    add_executable(slopfab_krea_vulkan_tests tests/harness.cpp tests/test_main.cpp tests/test_krea_vulkan.cpp)
    target_link_libraries(slopfab_krea_vulkan_tests PRIVATE slopfab_vulkan)
    add_test(NAME krea_vulkan COMMAND slopfab_krea_vulkan_tests)
    set_tests_properties(krea_vulkan PROPERTIES LABELS synthetic SKIP_RETURN_CODE 77 RESOURCE_LOCK slopfab_gpu)
    add_executable(slopfab_image_vulkan_tests tests/harness.cpp tests/test_main.cpp tests/test_image_models_vulkan.cpp)
    target_link_libraries(slopfab_image_vulkan_tests PRIVATE slopfab_vulkan)
    add_test(NAME image_vulkan COMMAND slopfab_image_vulkan_tests)
    set_tests_properties(image_vulkan PROPERTIES LABELS synthetic SKIP_RETURN_CODE 77 RESOURCE_LOCK slopfab_gpu)
    add_executable(slopfab_mossprobe_vulkan tools/mossprobe.cpp)
    target_compile_definitions(slopfab_mossprobe_vulkan PRIVATE SLOPFAB_IMAGE_VULKAN=1)
    target_link_libraries(slopfab_mossprobe_vulkan PRIVATE slopfab_vulkan)
    add_executable(slopfab_fiboprobe_vulkan tools/fiboprobe.cpp ${SLOPFAB_TOKENIZER_RESOURCES})
    target_compile_definitions(slopfab_fiboprobe_vulkan PRIVATE SLOPFAB_IMAGE_VULKAN=1)
    target_link_libraries(slopfab_fiboprobe_vulkan PRIVATE slopfab_vulkan)
    add_executable(slopfab_kreaprobe_vulkan tools/kreaprobe.cpp ${SLOPFAB_TOKENIZER_RESOURCES})
    target_compile_definitions(slopfab_kreaprobe_vulkan PRIVATE SLOPFAB_KREA_VULKAN=1)
    target_link_libraries(slopfab_kreaprobe_vulkan PRIVATE slopfab_vulkan)
    add_executable(slopfab_musicprobe_vulkan tools/musicprobe.cpp ${SLOPFAB_TOKENIZER_RESOURCES})
    target_compile_definitions(slopfab_musicprobe_vulkan PRIVATE SLOPFAB_MUSIC_VULKAN=1)
    target_link_libraries(slopfab_musicprobe_vulkan PRIVATE slopfab_vulkan)
  endif()
  if(TARGET slopfab_cuda)
    add_executable(slopfab_musicprobe tools/musicprobe.cpp ${SLOPFAB_TOKENIZER_RESOURCES})
    target_link_libraries(slopfab_musicprobe PRIVATE slopfab_cuda)
    add_executable(slopfab_w4a8probe tools/w4a8probe.cpp)
    target_link_libraries(slopfab_w4a8probe PRIVATE slopfab_cuda)
    add_executable(slopfab_kreaprobe tools/kreaprobe.cpp ${SLOPFAB_TOKENIZER_RESOURCES})
    target_link_libraries(slopfab_kreaprobe PRIVATE slopfab_generation)
    add_executable(slopfab_fiboprobe tools/fiboprobe.cpp ${SLOPFAB_TOKENIZER_RESOURCES})
    target_link_libraries(slopfab_fiboprobe PRIVATE slopfab_generation)
    add_executable(slopfab_mossprobe tools/mossprobe.cpp)
    target_link_libraries(slopfab_mossprobe PRIVATE slopfab_cuda)
    add_executable(slopfab_seedvr2_tests tests/harness.cpp tests/test_main.cpp tests/test_seedvr2_cuda.cu
      tests/test_seedvr2_image_ops.cu tests/test_seedvr2_runtime.cu
      tests/test_seedvr2_restore.cu tests/test_seedvr2_temporal.cu)
    target_link_libraries(slopfab_seedvr2_tests PRIVATE slopfab_generation)
    add_test(NAME seedvr2_cuda COMMAND slopfab_seedvr2_tests)
    set_tests_properties(seedvr2_cuda PROPERTIES LABELS integration SKIP_RETURN_CODE 77)
    add_executable(slopfab_seedvr2_perf tests/test_seedvr2_perf.cu)
    target_link_libraries(slopfab_seedvr2_perf PRIVATE slopfab_generation)
  endif()
  include(cmake/TestCoverage.cmake)
  if(TARGET slopfab_generation)
    if(Python3_Interpreter_FOUND)
      add_test(NAME upscale_cli COMMAND ${Python3_EXECUTABLE}
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_upscale_cli.py" "$<TARGET_FILE:slopfab>")
      set_tests_properties(upscale_cli PROPERTIES LABELS synthetic TIMEOUT 60
        ENVIRONMENT "SLOPFAB_CONFIG=${CMAKE_CURRENT_BINARY_DIR}/cli-test-config.json")
    endif()
    add_executable(slopfab_upscale_tests tests/harness.cpp tests/test_main.cpp tests/test_upscale.cpp)
    target_link_libraries(slopfab_upscale_tests PRIVATE slopfab_generation)
    slopfab_test_suite(upscale slopfab_upscale_tests integration)
    add_executable(slopfab_latent_upscale_tests tests/harness.cpp tests/test_main.cpp tests/test_latent_upscale.cpp)
    target_link_libraries(slopfab_latent_upscale_tests PRIVATE slopfab_generation)
    slopfab_test_suite(latent_upscale slopfab_latent_upscale_tests integration)
    add_executable(slopfab_generation_tests tests/harness.cpp tests/test_main.cpp
      tests/test_lcs_calibration.cpp
      tests/test_generation_backends.cpp)
    target_link_libraries(slopfab_generation_tests PRIVATE slopfab_generation)
    add_test(NAME generation_backends COMMAND slopfab_generation_tests)
    set_tests_properties(generation_backends PROPERTIES LABELS synthetic SKIP_RETURN_CODE 77
      ENVIRONMENT "SLOPFAB_TEST_CATEGORY=synthetic")
    add_test(NAME lcs_calibration_integration COMMAND slopfab_generation_tests)
    set_tests_properties(lcs_calibration_integration PROPERTIES LABELS integration SKIP_RETURN_CODE 77
      ENVIRONMENT "SLOPFAB_TEST_FILTER=lcs_real_vae_calibration;SLOPFAB_TEST_CATEGORY=integration"
      RESOURCE_LOCK slopfab_gpu)
  endif()
  # Host tests. Each area contributes its own translation unit and registers
  # its cases with the shared harness, so adding tests never touches a file
  # someone else is editing.
  add_executable(slopfab_tests
    tests/test_sampling_effect.cpp
    tests/test_lcs.cpp
    tests/test_krea.cpp
    tests/test_clip_projection.cpp
    tests/test_ideogram.cpp
    tests/test_snapback.cpp
    tests/test_fibo.cpp
    tests/test_music.cpp
    tests/test_moss.cpp
    tests/test_seedvr2.cpp
    tests/harness.cpp
    tests/test_main.cpp
    tests/test_adaln.cpp
    tests/test_offload.cpp
    tests/test_audio_primitives.cpp
    tests/test_chunking.cpp
    tests/test_continuation.cpp
    tests/test_latent_pack.cpp
    tests/test_compare_metrics.cpp
    tests/test_decode_pipeline.cpp
    tests/test_stillprobe.cpp
    tests/test_image.cpp
    tests/test_inpaint.cpp
    tests/test_reference_media.cpp
    tests/test_refmod.cpp
    tests/test_noise.cpp
    tests/test_packing.cpp
    tests/test_ref2va.cpp
    tests/test_vsa.cpp
    tests/test_veda.cpp
    tests/test_safetensors.cpp
    tests/test_pipeline.cpp
    tests/test_model_descriptor.cpp
    tests/test_ph3_image.cpp
    tests/test_h3_image.cpp
    tests/test_model_geometry.cpp
    tests/test_attention_descriptor.cpp
    tests/test_prompt_embedding.cpp
    tests/test_lora.cpp
    tests/test_hyperflow.cpp
    tests/test_sampler.cpp
    tests/test_sampling_settings.cpp
    tests/test_audio_steps.cpp
    tests/test_conditioning_settings.cpp
    tests/test_remake.cpp
    tests/test_regenerate.cpp
    tests/test_sampling_plan.cpp
    tests/test_step_cache.cpp
    tests/test_motion_cache.cpp
    tests/test_block_cache.cpp
    tests/test_tile_merge.cpp
    tests/test_tokenizer.cpp
    tests/test_sol_h3.cpp
    tests/test_pi_h3.cpp
    tests/test_tokenizer_json.cpp
    tests/test_qwen_vision.cpp
    tests/test_output.cpp
    tests/test_device_tensor.cpp
  )
  target_link_libraries(slopfab_tests PRIVATE slopfab_core)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(slopfab_tests PRIVATE PNG::PNG JPEG::JPEG)
  endif()
  if(MSVC)
    target_compile_options(slopfab_tests PRIVATE /W4 /permissive- /utf-8 /EHsc)
  else()
    target_compile_options(slopfab_tests PRIVATE -Wall -Wextra)
  endif()
  add_test(NAME unit COMMAND slopfab_tests)
  set_tests_properties(unit PROPERTIES LABELS synthetic SKIP_RETURN_CODE 77)
  add_executable(slopfab_native_media_tests tests/test_native_media.cpp src/cli/native_media.cpp)
  target_link_libraries(slopfab_native_media_tests PRIVATE slopfab_core)
  add_test(NAME native_media COMMAND slopfab_native_media_tests)
  add_library(slopfab_cli_test_support STATIC src/cli/agent.cpp
    src/cli/frames.cpp src/cli/pipe_process.cpp src/cli/script_process.cpp
    src/cli/native_media.cpp src/cli/model_assets.cpp src/cli/help.cpp src/cli/startup.cpp src/cli/settings.cpp src/cli/projects.cpp)
  target_include_directories(slopfab_cli_test_support PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_link_libraries(slopfab_cli_test_support PUBLIC slopfab_core ${CMAKE_DL_LIBS})
  if(WIN32)
    target_link_libraries(slopfab_cli_test_support PUBLIC shell32)
  endif()
  if(TARGET slopfab_cuda)
    target_link_libraries(slopfab_cli_test_support PUBLIC slopfab_cuda)
  endif()
  add_executable(slopfab_cli_delivery_tests tests/test_cli_delivery.cpp)
  target_link_libraries(slopfab_cli_delivery_tests PRIVATE slopfab_cli_test_support)
  add_test(NAME cli_delivery COMMAND slopfab_cli_delivery_tests)
  if(Python3_Interpreter_FOUND)
    add_executable(slopfab_auto_update_fixture tests/auto_update_fixture.cpp src/cli/auto_update.cpp)
    target_link_libraries(slopfab_auto_update_fixture PRIVATE slopfab_cli_test_support)
    add_test(NAME auto_update_cli COMMAND ${Python3_EXECUTABLE}
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_auto_update.py"
      "$<TARGET_FILE:slopfab_auto_update_fixture>" "$<TARGET_FILE:slopfab>")
    set_tests_properties(auto_update_cli PROPERTIES LABELS synthetic TIMEOUT 60)
  endif()
  add_executable(slopfab_startup_tests tests/test_startup.cpp src/cli/startup.cpp)
  target_link_libraries(slopfab_startup_tests PRIVATE ${CMAKE_DL_LIBS})
  add_test(NAME cli_startup COMMAND slopfab_startup_tests)

  if(SLOPFAB_ENABLE_VULKAN)
    add_executable(slopfab_vulkan_w4a8probe tools/vulkan_w4a8probe.cpp)
    target_link_libraries(slopfab_vulkan_w4a8probe PRIVATE slopfab_vulkan)
    add_executable(slopfab_vulkan_tests tests/harness.cpp tests/test_vulkan.cpp
      tests/test_vulkan_pipeline_sets.cpp
      tests/test_music_vulkan.cpp
      tests/test_vulkan_conditioner_synthetic.cpp
      tests/test_vulkan_conditioner_checkpoint.cpp
      tests/test_vulkan_conditioner_integration.cpp
      tests/test_vulkan_dit_synthetic_1.cpp
      tests/test_vulkan_dit_synthetic_2.cpp
      tests/test_vulkan_dit_synthetic_3.cpp
      tests/test_vulkan_dit_integration.cpp
      tests/test_vulkan_attention_synthetic.cpp
      tests/test_veda_vulkan.cpp
      tests/test_vulkan_linear_synthetic.cpp
      tests/test_vulkan_runtime_synthetic.cpp
      tests/test_vulkan_upscale.cpp
      tests/test_vulkan_codec_synthetic.cpp
      tests/test_vulkan_dit_checkpoint.cpp)
    target_link_libraries(slopfab_vulkan_tests PRIVATE slopfab_vulkan)
    if(SLOPFAB_WITH_DIRECTSTORAGE)
      add_executable(slopfab_vulkan_directstorage_tests tests/test_vulkan_direct_storage.cpp)
      target_link_libraries(slopfab_vulkan_directstorage_tests PRIVATE slopfab_vulkan)
      slopfab_test_suite(vulkan_directstorage slopfab_vulkan_directstorage_tests)
    endif()
    set(SLOPFAB_AFFINE_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/affine.comp")
    set(SLOPFAB_AFFINE_SPV "${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/affine.comp.spv")
    file(READ "${SLOPFAB_AFFINE_SOURCE}" SLOPFAB_AFFINE_SOURCE_TEXT)
    string(REPLACE "\r\n" "\n" SLOPFAB_AFFINE_SOURCE_TEXT "${SLOPFAB_AFFINE_SOURCE_TEXT}")
    string(SHA256 SLOPFAB_AFFINE_SOURCE_HASH "${SLOPFAB_AFFINE_SOURCE_TEXT}")
    file(SHA256 "${SLOPFAB_AFFINE_SPV}" SLOPFAB_AFFINE_SPV_HASH)
    if(NOT SLOPFAB_AFFINE_SOURCE_HASH STREQUAL
        "5ff2705b9c300adbdb476d393226f0dda0a3e23dd7b1eda9ac8095a9165345cd" OR
       NOT SLOPFAB_AFFINE_SPV_HASH STREQUAL
        "75c8343ac68d52af2c5908db040af9768f6abbce9df0a82268d131afbfc2ede5")
      message(FATAL_ERROR
        "slopfab: affine.comp or its checked-in SPIR-V changed. Regenerate with the "
        "documented glslang command, verify the shader test, and update both hashes")
    endif()
    target_compile_definitions(slopfab_vulkan_tests PRIVATE
      SLOPFAB_TEST_AFFINE_SPV_PATH="affine.comp.spv"
      SLOPFAB_TEST_ATTENTION_PREPARE_SPV_PATH="tensor_attention_prepare.comp.spv"
      SLOPFAB_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_custom_command(TARGET slopfab_vulkan_tests POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${SLOPFAB_AFFINE_SPV}" "$<TARGET_FILE_DIR:slopfab_vulkan_tests>/affine.comp.spv"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${SLOPFAB_TENSOR_ATTENTION_PREPARE_SPV}"
        "$<TARGET_FILE_DIR:slopfab_vulkan_tests>/tensor_attention_prepare.comp.spv"
      VERBATIM)
    if(MSVC)
      target_compile_options(slopfab_vulkan_tests PRIVATE /W4 /permissive- /utf-8 /EHsc)
    else()
      target_compile_options(slopfab_vulkan_tests PRIVATE -Wall -Wextra)
    endif()
    slopfab_test_suite(vulkan slopfab_vulkan_tests checkpoint integration)
  endif()

  if(SLOPFAB_ENABLE_CUDA AND SLOPFAB_ENABLE_VULKAN)
    add_executable(slopfab_tensor_backend_tests
      tests/harness.cpp tests/allocation_guard.cpp
      tests/test_tensor_backends.cu
      tests/test_tensor_backends_reference_synthetic.cu
      tests/test_tensor_backends_arithmetic_synthetic.cu
      tests/test_tensor_backends_pointwise_synthetic_1.cu
      tests/test_tensor_backends_pointwise_synthetic_2.cu
      tests/test_tensor_backends_attention_synthetic_1.cu
      tests/test_tensor_backends_attention_synthetic_2.cu
      tests/test_tensor_backends_attention_benchmark.cu
      tests/test_tensor_backends_attention_checkpoint.cu
      tests/test_tensor_backends_dit_synthetic.cu
      tests/test_ph3_image_gpu.cu
      tests/test_tensor_backends_conditioner_synthetic.cu
      tests/test_tensor_backends_conditioner_checkpoint.cu
      tests/test_tensor_backends_conditioner_integration_1.cu
      tests/test_tensor_backends_conditioner_integration_2.cu
      tests/test_tensor_backends_dit_checkpoint.cu
      tests/test_tensor_backends_dit_integration_1.cu
      tests/test_tensor_backends_dit_integration_2.cu
      tests/test_tensor_backends_pointwise_benchmark.cu
      tests/test_tensor_backends_normalization_synthetic.cu
      tests/test_tensor_backends_linear_synthetic.cu
      tests/test_tensor_backends_linear_checkpoint.cu
      tests/test_tensor_backends_linear_benchmark.cu
      tests/test_tensor_backends_vae_synthetic.cu
      tests/test_tensor_backends_reference_integration.cu
      tests/test_tensor_backends_vae_integration.cu tests/test_audio_vulkan.cu
      tests/test_audio_vulkan_checkpoint.cu
      tests/test_audio_vulkan_decoder_integration.cu
      tests/test_audio_vulkan_integration.cu tests/test_lora_backends.cu
      tests/test_vsa_vulkan.cu)
    target_link_libraries(slopfab_tensor_backend_tests PRIVATE
      slopfab_generation slopfab_cuda slopfab_vulkan)
    target_compile_definitions(slopfab_tensor_backend_tests PRIVATE
      SLOPFAB_TEST_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    if(WIN32)
      target_link_libraries(slopfab_tensor_backend_tests PRIVATE bcrypt)
    endif()
    if(MSVC)
      target_compile_options(slopfab_tensor_backend_tests PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/utf-8;/EHsc>)
    endif()
    slopfab_test_suite(tensor_backends slopfab_tensor_backend_tests checkpoint integration benchmark)
  endif()

  if(SLOPFAB_ENABLE_CUDA)
    add_executable(slopfab_cublas_dispatch_tests tests/test_cublas_dispatch.cpp)
    target_link_libraries(slopfab_cublas_dispatch_tests PRIVATE slopfab_cuda)
    if(WIN32)
      add_test(NAME cublas_cuda12 COMMAND slopfab_cublas_dispatch_tests 12)
      set_tests_properties(cublas_cuda12 PROPERTIES
        ENVIRONMENT "SLOPFAB_CUDA_VERSION=12")
      add_test(NAME cublas_cuda13 COMMAND slopfab_cublas_dispatch_tests 13)
      set_tests_properties(cublas_cuda13 PROPERTIES
        ENVIRONMENT "SLOPFAB_CUDA_VERSION=13")
      add_test(NAME cublas_auto_prefer13 COMMAND slopfab_cublas_dispatch_tests auto)
      set_tests_properties(cublas_auto_prefer13 PROPERTIES
        ENVIRONMENT "SLOPFAB_CUDA_VERSION=auto")
      add_test(NAME cublas_auto_load_fallback
        COMMAND slopfab_cublas_dispatch_tests auto-fallback)
      add_test(NAME cublas_explicit_load_failure
        COMMAND slopfab_cublas_dispatch_tests broken-13)
    else()
      add_executable(slopfab_cublas_linked_dispatch_tests
        tests/test_cublas_linked_dispatch.cpp)
      target_link_libraries(slopfab_cublas_linked_dispatch_tests PRIVATE slopfab_cuda)
      add_test(NAME cublas_linked_auto
        COMMAND slopfab_cublas_linked_dispatch_tests auto success)
      add_test(NAME cublas_linked_matching
        COMMAND slopfab_cublas_linked_dispatch_tests
          ${CUDAToolkit_VERSION_MAJOR} success)
      if(CUDAToolkit_VERSION_MAJOR EQUAL 12)
        set(SLOPFAB_CUBLAS_MISMATCH_MAJOR 13)
      else()
        set(SLOPFAB_CUBLAS_MISMATCH_MAJOR 12)
      endif()
      add_test(NAME cublas_linked_mismatch
        COMMAND slopfab_cublas_linked_dispatch_tests
          ${SLOPFAB_CUBLAS_MISMATCH_MAJOR} failure)
      add_test(NAME cublas_linked_environment_matching
        COMMAND slopfab_cublas_linked_dispatch_tests environment success)
      set_tests_properties(cublas_linked_environment_matching PROPERTIES
        ENVIRONMENT "SLOPFAB_CUDA_VERSION=${CUDAToolkit_VERSION_MAJOR}")
      add_test(NAME cublas_linked_environment_mismatch
        COMMAND slopfab_cublas_linked_dispatch_tests environment failure)
      set_tests_properties(cublas_linked_environment_mismatch PROPERTIES
        ENVIRONMENT "SLOPFAB_CUDA_VERSION=${SLOPFAB_CUBLAS_MISMATCH_MAJOR}")
    endif()

    if(SLOPFAB_WITH_DIRECTSTORAGE)
      add_executable(slopfab_directstorage_tests tests/test_direct_storage.cpp)
      target_link_libraries(slopfab_directstorage_tests PRIVATE slopfab_cuda)
      slopfab_test_suite(directstorage slopfab_directstorage_tests integration)
    endif()

    add_executable(slopfab_kernel_tests
      tests/harness.cpp
      tests/test_kernels.cu
      tests/test_attention_plan.cu
      tests/test_nn_kernels.cu
      tests/test_nn_kernels_linear_synthetic.cu
      tests/test_nn_kernels_nvfp4_synthetic.cu
      tests/test_nn_kernels_attention_synthetic.cu
      tests/test_nn_kernels_attention_ranges_synthetic.cu
      tests/test_nn_kernels_workspace_synthetic.cu
      tests/test_music_cuda_runtime.cu
      tests/test_ideogram_cuda.cu
      tests/test_nn_kernels_nvfp4_benchmark.cu
      tests/test_nn_kernels_operators_benchmark.cu
      tests/test_nn_kernels_vision_synthetic.cu
      tests/test_nn_kernels_vision_integration.cu
      tests/test_reference_encoder.cu
      tests/test_audio_vae.cu
        tests/test_transformer.cu
      tests/test_transformer_loading_synthetic.cu
      tests/test_transformer_denoise_synthetic.cu
      tests/test_transformer_checkpoint.cu
        tests/test_vsa.cu
      tests/test_veda.cu
      tests/test_encoder.cu
      tests/test_encoder_loading_synthetic.cu
      tests/test_encoder_checkpoint.cu
      tests/test_encoder_checkpoint_integration.cu
      tests/test_keyframe_encoder.cu
      tests/test_vit_decoder.cu
      tests/test_int8_weight.cu
    )
    target_link_libraries(slopfab_kernel_tests PRIVATE slopfab_generation)
    slopfab_test_suite(kernels slopfab_kernel_tests checkpoint integration benchmark)
    add_test(NAME kernels_reference_staging COMMAND slopfab_kernel_tests)
    set_tests_properties(kernels_reference_staging PROPERTIES
      LABELS "synthetic;kernels" RESOURCE_LOCK slopfab_gpu SKIP_RETURN_CODE 77
      WORKING_DIRECTORY "$<TARGET_FILE_DIR:slopfab_kernel_tests>"
      ENVIRONMENT "SLOPFAB_TEST_FILTER=transformer_reference_cache;SLOPFAB_REFERENCE_CACHE_RAM_MIB=0;SLOPFAB_DIRECTSTORAGE=0")
    add_test(NAME kernels_layer_staging COMMAND slopfab_kernel_tests)
    set_tests_properties(kernels_layer_staging PROPERTIES
      LABELS "synthetic;kernels" RESOURCE_LOCK slopfab_gpu SKIP_RETURN_CODE 77
      WORKING_DIRECTORY "$<TARGET_FILE_DIR:slopfab_kernel_tests>"
      ENVIRONMENT "SLOPFAB_TEST_FILTER=transformer_offloaded;SLOPFAB_LAYER_VRAM_MIB=0;SLOPFAB_LAYER_RAM_MIB=0;SLOPFAB_DIRECTSTORAGE=0")
    add_test(NAME kernels_debug_memory COMMAND slopfab_kernel_tests)
    set_tests_properties(kernels_debug_memory PROPERTIES
      LABELS "synthetic;kernels" RESOURCE_LOCK slopfab_gpu SKIP_RETURN_CODE 77
      WORKING_DIRECTORY "$<TARGET_FILE_DIR:slopfab_kernel_tests>"
      ENVIRONMENT "SLOPFAB_TEST_FILTER=debug_memory_planner;SLOPFAB_DEBUG_VRAM_MIB=6144;SLOPFAB_DEBUG_RAM_MIB=16384")

    if(WIN32)
      add_test(NAME cuda_version_option
        COMMAND slopfab --cuda-version=12 --help)
      add_test(NAME cuda_version_invalid
        COMMAND slopfab --cuda-version=invalid --help)
      set_tests_properties(cuda_version_invalid PROPERTIES WILL_FAIL TRUE)
    endif()
  endif()

  # The C ABI is tested through the DLL rather than by compiling capi.cpp into
  # the test binary, which is the only way the interesting failures show up:
  # a missing export, a mangled name, a calling-convention mismatch and a
  # struct the two sides lay out differently are all link- or run-time
  # properties of the module, invisible to a test that includes the source.
  if(SLOPFAB_BUILD_C_API)
    # Its own main, not tests/test_main.cpp: that file carries C++ test cases
    # of its own and would drag slopfab_core into a binary whose entire point is
    # linking nothing but the DLL.
    add_executable(slopfab_capi_tests tests/harness.cpp tests/test_capi.cpp)
    target_link_libraries(slopfab_capi_tests PRIVATE slopfab_c)
    target_include_directories(slopfab_capi_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(MSVC)
      target_compile_options(slopfab_capi_tests PRIVATE /W4 /permissive- /utf-8)
    else()
      target_compile_options(slopfab_capi_tests PRIVATE -Wall -Wextra)
    endif()
    target_compile_definitions(slopfab_capi_tests PRIVATE
      SLOPFAB_TEST_WITH_CUDA=$<BOOL:${SLOPFAB_ENABLE_CUDA}>)
    add_test(NAME capi COMMAND slopfab_capi_tests)
    set_tests_properties(capi PROPERTIES LABELS integration SKIP_RETURN_CODE 77)

    add_executable(slopfab_capi_cuda_dispatch_tests tests/test_capi_cuda_dispatch.cpp)
    target_link_libraries(slopfab_capi_cuda_dispatch_tests PRIVATE slopfab_c)
    target_include_directories(slopfab_capi_cuda_dispatch_tests PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(MSVC)
      target_compile_options(slopfab_capi_cuda_dispatch_tests PRIVATE
        /W4 /permissive- /utf-8)
    else()
      target_compile_options(slopfab_capi_cuda_dispatch_tests PRIVATE -Wall -Wextra)
    endif()
    if(WIN32 AND SLOPFAB_ENABLE_CUDA)
      add_test(NAME capi_cublas_cuda12 COMMAND slopfab_capi_cuda_dispatch_tests 12)
      add_test(NAME capi_cublas_cuda13 COMMAND slopfab_capi_cuda_dispatch_tests 13)
    endif()
  endif()
  # Tests must never fetch or install public releases. The automatic updater
  # test explicitly enables its isolated fixture worker with a stub updater.
  get_property(slopfab_registered_tests DIRECTORY PROPERTY TESTS)
  set_property(TEST ${slopfab_registered_tests} APPEND PROPERTY ENVIRONMENT "SLOPFAB_NO_AUTO_UPDATE=1")
endif()

