cmake_minimum_required(VERSION 3.18)
project(image_detector CXX CUDA)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置CUDA路径和版本（您指定的CUDA 11.8）
set(CUDA_TOOLKIT_ROOT_DIR /usr/local/cuda-11.8)
set(CUDA_VERSION 11.8)

# 设置TensorRT路径和版本（您指定的TensorRT 10.3）
set(TENSORRT_ROOT /home/wyh/TensorRT-10.3.0.26)

# 设置cuDNN路径和版本（您指定的cuDNN 8.9.7）
set(CUDNN_ROOT /home/wyh/cudnn-linux-x86_64-8.9.7.29_cuda11-archive)

# 启用CUDA静态运行时
option(CUDA_USE_STATIC_CUDA_RUNTIME ON)

# 添加编译选项，禁止弃用警告
set(CMAKE_BUILD_TYPE Debug)
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")  # -O0 关闭优化，避免调试时代码位置错乱
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-deprecated-declarations")
set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -Wno-deprecated-declarations")

# 查找CUDA
find_package(CUDA ${CUDA_VERSION} REQUIRED)
if(CUDA_FOUND)
    message(STATUS "CUDA Version: ${CUDA_VERSION}")
    message(STATUS "CUDA Include Paths: ${CUDA_INCLUDE_DIRS}")
    message(STATUS "CUDA Libraries: ${CUDA_LIBRARIES}")
else()
    message(FATAL_ERROR "CUDA ${CUDA_VERSION} not found. Please install CUDA ${CUDA_VERSION}.")
endif()

# 配置TensorRT
if(EXISTS ${TENSORRT_ROOT})  
    set(TENSORRT_INCLUDE_DIRS ${TENSORRT_ROOT}/include)
    set(TENSORRT_LIBRARIES ${TENSORRT_ROOT}/lib/libnvinfer.so ${TENSORRT_ROOT}/lib/libnvonnxparser.so ${TENSORRT_ROOT}/lib/libnvinfer_plugin.so)
    message(STATUS "TensorRT Include Paths: ${TENSORRT_INCLUDE_DIRS}")
    message(STATUS "TensorRT Libraries: ${TENSORRT_LIBRARIES}")
else()
    message(FATAL_ERROR "TensorRT 10.3 not found at ${TENSORRT_ROOT}. Please install TensorRT 10.3.")
endif()

# 配置cuDNN
if(EXISTS ${CUDNN_ROOT})  
    set(CUDNN_INCLUDE_DIRS ${CUDNN_ROOT}/include)
    set(CUDNN_LIBRARIES ${CUDNN_ROOT}/lib/libcudnn.so)
    message(STATUS "cuDNN Include Paths: ${CUDNN_INCLUDE_DIRS}")
    message(STATUS "cuDNN Libraries: ${CUDNN_LIBRARIES}")
else()
    message(FATAL_ERROR "cuDNN 8.9.7 not found at ${CUDNN_ROOT}. Please install cuDNN 8.9.7.")
endif()

# 查找OpenCV
find_package(OpenCV REQUIRED)
if(OpenCV_FOUND)
    message(STATUS "OpenCV Version: ${OpenCV_VERSION}")
    message(STATUS "OpenCV Include Paths: ${OpenCV_INCLUDE_DIRS}")
    message(STATUS "OpenCV Libraries: ${OpenCV_LIBS}")
else()
    message(FATAL_ERROR "OpenCV not found. Please install OpenCV.")
endif()

# 查找Eigen3
find_package(Eigen3 REQUIRED)
if(Eigen3_FOUND)
    message(STATUS "Eigen3 Version: ${Eigen3_VERSION}")
    message(STATUS "Eigen3 Include Paths: ${Eigen3_INCLUDE_DIRS}")
else()
    message(FATAL_ERROR "Eigen3 not found. Please install Eigen3: sudo apt-get install libeigen3-dev")
endif()

# 添加yolo子目录
add_subdirectory(yolo)

# 添加BoTSORT-cpp子目录
add_subdirectory(BoTSORT-cpp)

# 添加utils子目录
add_subdirectory(utils)

# 添加cascade_tracker_cpp子目录
add_subdirectory(cascade_tracker_cpp)

# 添加头文件目录
include_directories(
    ${PROJECT_SOURCE_DIR}
    ${CUDA_INCLUDE_DIRS}
    ${TENSORRT_INCLUDE_DIRS}
    ${CUDNN_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
    ${Eigen3_INCLUDE_DIRS}  # 新增：Eigen3头文件路径
    ${PROJECT_SOURCE_DIR}/yolo
    ${PROJECT_SOURCE_DIR}/BoTSORT-cpp/botsort/include
    ${PROJECT_SOURCE_DIR}/BoTSORT-cpp/botsort/include/TRT_InferenceEngine
    ${PROJECT_SOURCE_DIR}/utils/include
    ${PROJECT_SOURCE_DIR}/cascade_tracker_cpp/include
)

# 添加图像检测可执行文件
add_executable(image_detector 
    image_detector.cpp
)

# 添加视频检测可执行文件
add_executable(video_detector 
    video_detector.cpp
)

# 链接库 - 图像检测器
target_link_libraries(image_detector
    yolo
    ${CUDA_LIBRARIES}
    ${TENSORRT_LIBRARIES}
    ${CUDNN_LIBRARIES}
    ${OpenCV_LIBS}
    
)

# 链接库 - 视频检测器
target_link_libraries(video_detector 
    yolo  # 添加yolo库，包含load函数的实现
    cascade_tracker_cpp  
    botsort  
    utils
    ${CUDA_LIBRARIES}
    ${TENSORRT_LIBRARIES}
    ${CUDNN_LIBRARIES}
    ${OpenCV_LIBS}
)

# 定义宏
target_compile_definitions(image_detector PRIVATE -DAPI_EXPORTS)
target_compile_definitions(video_detector PRIVATE -DAPI_EXPORTS)

# 设置CUDA架构属性
set_target_properties(image_detector PROPERTIES
    CUDA_ARCHITECTURES "61;70;75;80;86;89"  # 新增 89 以支持 Ada Lovelace 架构（RTX 40 系列）
)

set_target_properties(video_detector PROPERTIES
    CUDA_ARCHITECTURES "61;70;75;80;86;89"  # 新增 89 以支持 Ada Lovelace 架构（RTX 40 系列）
)

# 设置运行时路径
set_target_properties(image_detector PROPERTIES
    INSTALL_RPATH_USE_LINK_PATH TRUE
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN/BoTSORT-cpp/botsort"
)

set_target_properties(video_detector PROPERTIES
    INSTALL_RPATH_USE_LINK_PATH TRUE
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN/BoTSORT-cpp/botsort"
)

message(STATUS "CMake configuration completed successfully!")
message(STATUS "To build the project, run: cmake --build .")
message(STATUS "Available executables:")
message(STATUS "  - Image detector: ./image_detector <input_image> <output_image>")
message(STATUS "  - Video detector: ./video_detector <input_video> <output_video>")