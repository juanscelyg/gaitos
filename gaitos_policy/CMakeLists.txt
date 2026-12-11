# Copyright 2026 Juan S. Cely G.
# Licensed under the Apache License, Version 2.0 (see LICENSE)

cmake_minimum_required(VERSION 3.20)
project(gaitos_policy)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(gaitos_core REQUIRED)
find_package(pluginlib REQUIRED)

# ONNX Runtime (MIT, Microsoft): ONNXRUNTIME_ROOT (a folder with include/ and lib/), else an
# installed one with its headers, else the official release, downloaded and installed with this
# package (only x86_64 Linux here; on other machines give ONNXRUNTIME_ROOT).
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime folder (include/, lib/)")
option(GAITOS_FETCH_ONNXRUNTIME "Download ONNX Runtime if it is not found" ON)
set(ORT_VERSION 1.23.2)
set(ORT_BUNDLED OFF)
if(ONNXRUNTIME_ROOT)
  find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h PATHS ${ONNXRUNTIME_ROOT}/include NO_DEFAULT_PATH)
  find_library(ORT_LIBRARY onnxruntime PATHS ${ONNXRUNTIME_ROOT}/lib NO_DEFAULT_PATH)
else()
  find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime)
  find_library(ORT_LIBRARY onnxruntime)
endif()
if((NOT ORT_INCLUDE_DIR OR NOT ORT_LIBRARY) AND GAITOS_FETCH_ONNXRUNTIME AND NOT ONNXRUNTIME_ROOT)
  if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    message(FATAL_ERROR "ONNX Runtime not found: give -DONNXRUNTIME_ROOT=<folder> on ${CMAKE_SYSTEM_PROCESSOR}")
  endif()
  include(FetchContent)
  FetchContent_Declare(onnxruntime
    URL https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz
    URL_HASH SHA256=1fa4dcaef22f6f7d5cd81b28c2800414350c10116f5fdd46a2160082551c5f9b
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SOURCE_SUBDIR no_cmake)   # only download (its lib/cmake config has wrong paths)
  FetchContent_MakeAvailable(onnxruntime)
  set(ORT_INCLUDE_DIR ${onnxruntime_SOURCE_DIR}/include)
  set(ORT_LIBRARY ${onnxruntime_SOURCE_DIR}/lib/libonnxruntime.so.${ORT_VERSION})
  set(ORT_BUNDLED ON)
endif()
if(NOT ORT_INCLUDE_DIR OR NOT ORT_LIBRARY)
  message(FATAL_ERROR "ONNX Runtime not found (give -DONNXRUNTIME_ROOT=<folder>)")
endif()
message(STATUS "ONNX Runtime: ${ORT_LIBRARY} (headers ${ORT_INCLUDE_DIR})")
add_library(gaitos_onnxruntime SHARED IMPORTED)
set_target_properties(gaitos_onnxruntime PROPERTIES
  IMPORTED_LOCATION ${ORT_LIBRARY}
  INTERFACE_INCLUDE_DIRECTORIES ${ORT_INCLUDE_DIR})

add_library(gaitos_policy SHARED
  src/OnnxPolicy.cpp
  src/PolicyController.cpp
)
target_include_directories(gaitos_policy PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>
)
target_link_libraries(gaitos_policy
  PUBLIC gaitos_core::gaitos_core
  PRIVATE gaitos_onnxruntime pluginlib::pluginlib
)
# The bundled libonnxruntime is installed next to the plugin
set_target_properties(gaitos_policy PROPERTIES INSTALL_RPATH "$ORIGIN")

install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
install(TARGETS gaitos_policy EXPORT export_${PROJECT_NAME}
  LIBRARY DESTINATION lib ARCHIVE DESTINATION lib RUNTIME DESTINATION bin)
if(ORT_BUNDLED)
  # Under its SONAME, which is what the plugin asks for at run time
  install(FILES ${ORT_LIBRARY} DESTINATION lib RENAME libonnxruntime.so.1)
  install(FILES ${onnxruntime_SOURCE_DIR}/LICENSE DESTINATION share/${PROJECT_NAME}
    RENAME ONNXRUNTIME_LICENSE)
endif()
install(DIRECTORY params DESTINATION share/${PROJECT_NAME})
install(DIRECTORY models DESTINATION share/${PROJECT_NAME})
install(FILES test/models/go2_zero.onnx DESTINATION share/${PROJECT_NAME}/models)
install(PROGRAMS scripts/make_test_policies.py DESTINATION lib/${PROJECT_NAME})
pluginlib_export_plugin_description_file(gaitos_core plugins.xml)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(gaitos_system REQUIRED)
  find_package(ament_index_cpp REQUIRED)
  ament_add_gtest(test_policy test/test_policy.cpp TIMEOUT 300)
  target_link_libraries(test_policy gaitos_policy gaitos_system::gaitos_system
    ament_index_cpp::ament_index_cpp)
  target_compile_definitions(test_policy PRIVATE
    GAITOS_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/.."
    MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/models")
endif()

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(gaitos_core)
ament_package()
