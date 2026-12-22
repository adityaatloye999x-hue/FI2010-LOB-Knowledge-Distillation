cmake_minimum_required(VERSION 3.20)
project(fi2010_onnx_benchmark LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED ONNXRUNTIME_ROOT)
  if(DEFINED ENV{ONNXRUNTIME_ROOT})
    set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}")
  else()
    message(FATAL_ERROR "Set ONNXRUNTIME_ROOT to the extracted official ONNX Runtime C++ SDK")
  endif()
endif()

find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
  PATHS "${ONNXRUNTIME_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
find_library(ONNXRUNTIME_LIBRARY onnxruntime
  PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

add_executable(fi2010_onnx_benchmark benchmark.cpp)
target_include_directories(fi2010_onnx_benchmark PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(fi2010_onnx_benchmark PRIVATE "${ONNXRUNTIME_LIBRARY}")
if(MSVC)
  target_compile_options(fi2010_onnx_benchmark PRIVATE /W4 /O2)
else()
  target_compile_options(fi2010_onnx_benchmark PRIVATE -Wall -Wextra -Wpedantic -O3)
endif()

if(WIN32)
  add_custom_command(TARGET fi2010_onnx_benchmark POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll"
      "$<TARGET_FILE_DIR:fi2010_onnx_benchmark>/onnxruntime.dll"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${ONNXRUNTIME_ROOT}/lib/onnxruntime_providers_shared.dll"
      "$<TARGET_FILE_DIR:fi2010_onnx_benchmark>/onnxruntime_providers_shared.dll")
endif()
