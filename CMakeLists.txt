cmake_minimum_required(VERSION 3.16)
project(trt_cpp_inference_template LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

# ---------------------------------------------------------------
# 依赖 1：OpenCV（取图、letterbox、画框）
# ---------------------------------------------------------------
find_package(OpenCV REQUIRED)

# ---------------------------------------------------------------
# 依赖 2：CUDA runtime
# 用 CMake 3.18+ 的 CUDAToolkit 组件；老版本退化为 find_package(CUDA)
# ---------------------------------------------------------------
find_package(CUDAToolkit QUIET)
if(NOT CUDAToolkit_FOUND)
  find_package(CUDA REQUIRED)
endif()

# ---------------------------------------------------------------
# 依赖 3：TensorRT
# 优先读环境变量 TENSORRT_ROOT，其次常见安装路径。
# 也可以直接 -DTENSORRT_ROOT=/path/to/TensorRT
# ---------------------------------------------------------------
set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}" CACHE PATH "TensorRT 根目录")
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
  HINTS ${TENSORRT_ROOT}/include
        /usr/include
        /usr/local/include
        /usr/include/x86_64-linux-gnu
        /usr/local/TensorRT/include
)
find_library(TENSORRT_LIB nvinfer
  HINTS ${TENSORRT_ROOT}/lib ${TENSORRT_ROOT}/lib64
        /usr/lib /usr/lib/x86_64-linux-gnu /usr/local/TensorRT/lib
)
find_library(TENSORRT_PARSER_LIB nvonnxparser
  HINTS ${TENSORRT_ROOT}/lib ${TENSORRT_ROOT}/lib64
        /usr/lib /usr/lib/x86_64-linux-gnu /usr/local/TensorRT/lib
)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIB)
  message(FATAL_ERROR
    "找不到 TensorRT。请设置 TENSORRT_ROOT，例如：\n"
    "  cmake .. -DTENSORRT_ROOT=/usr/local/TensorRT")
endif()
if(NOT TENSORRT_PARSER_LIB)
  message(WARNING "找不到 nvonnxparser，现场从 onnx 构建 engine 的功能将不可用")
endif()

add_executable(trt_demo
  src/main.cpp
  src/trt_engine.cpp
  src/preprocess.cpp
  src/preprocess.cu
  src/postprocess.cpp
)

target_include_directories(trt_demo PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE_DIR}
)

target_link_libraries(trt_demo PRIVATE
  ${OpenCV_LIBS}
  ${TENSORRT_LIB}
  ${TENSORRT_PARSER_LIB}
)

if(CUDAToolkit_FOUND)
  target_link_libraries(trt_demo PRIVATE CUDA::cudart)
else()
  target_link_libraries(trt_demo PRIVATE ${CUDA_LIBRARIES})
  target_include_directories(trt_demo PRIVATE ${CUDA_INCLUDE_DIRS})
endif()

message(STATUS "TensorRT include: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT lib    : ${TENSORRT_LIB}")
message(STATUS "OpenCV version  : ${OpenCV_VERSION}")
