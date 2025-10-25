cmake_minimum_required(VERSION 3.10)
cmake_policy(SET CMP0079 NEW)

project(yolo)
add_definitions(-std=c++11)
add_definitions(-DAPI_EXPORTS)
option(CUDA_USE_STATIC_CUDA_RUNTIME ON)
set(CMAKE_CXX_STANDARD 17)
SET(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-deprecated-declarations")

# 查找CUDA和OpenCV（已在父CMake中配置）
find_package(CUDA)
find_package(OpenCV REQUIRED)

# 直接使用父CMake中配置的TensorRT路径
include_directories(
    ${CUDA_INCLUDE_DIRS}
    ${TENSORRT_INCLUDE_DIRS}
    ${CUDNN_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
)

# 添加源文件
file(GLOB_RECURSE SRCS ${PROJECT_SOURCE_DIR}/*.cpp ${PROJECT_SOURCE_DIR}/*.cu)
add_library(yolo ${SRCS})

# 链接库
target_link_libraries(yolo 
    ${CUDA_LIBRARIES}
    ${TENSORRT_LIBRARIES}
    ${CUDNN_LIBRARIES}
    ${OpenCV_LIBS}
)