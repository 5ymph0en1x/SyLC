# The two libre images from SyPlay3D. A changed image requires a deliberate review.
set(loader "${CMAKE_CURRENT_SOURCE_DIR}/leap_slot0-libre.img")
set(emitter "${CMAKE_CURRENT_SOURCE_DIR}/emitter.img")
file(SHA256 "${loader}" loader_hash)
file(SHA256 "${emitter}" emitter_hash)
if(NOT loader_hash STREQUAL "dd49f30aa34a68f1c3915fbd9148f62fd5d6581ba412984438561fd62e8c1cf8"
   OR NOT emitter_hash STREQUAL "1e1c7224746fbb6b52ac81df7fcf4736b5b199d6333952dc2264c9ef0939c906")
    message(FATAL_ERROR "Unverified Leap image")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${loader}" "${emitter}")
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/leap_image.cpp"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${loader}" "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/leap_image.cpp"
            -DHEADER=leap/image.h -DSPACE=sj3d::leaptool -DNAME=kImage -P "${CMAKE_CURRENT_SOURCE_DIR}/embed.cmake"
    DEPENDS "${loader}" embed.cmake VERBATIM)
add_library(sylc_leap_core STATIC image.cpp sha256.cpp store.cpp prepare.cpp
            "${CMAKE_CURRENT_BINARY_DIR}/leap_image.cpp")
target_include_directories(sylc_leap_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_features(sylc_leap_core PUBLIC cxx_std_20)
target_compile_definitions(sylc_leap_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(sylc_leap_core PUBLIC bcrypt)
add_executable(sylc_leap main.cpp real_device.cpp)
target_link_libraries(sylc_leap PRIVATE sylc_leap_core mf mfplat mfreadwrite mfuuid ole32 strmiids
                      winusb cfgmgr32 shell32)
set_target_properties(sylc_leap PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(MSVC)
    set_property(TARGET sylc_leap_core sylc_leap PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
add_dependencies(mvc_demuxer_cpp sylc_leap)
add_executable(leap_tests EXCLUDE_FROM_ALL ../tests/tests.cpp ../tests/test_leap_tool.cpp)
target_link_libraries(leap_tests PRIVATE sylc_leap_core)
set_target_properties(leap_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(MSVC)
    set_property(TARGET leap_tests PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
