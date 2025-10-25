cmake_minimum_required(VERSION 3.10)
project(cascade_tracker_cpp)

# 将C++标准升级到C++17以支持结构化绑定特性
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找依赖库
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)

# 添加munkres-cpp子目录
add_subdirectory(munkres-cpp)

# 包含头文件目录
include_directories(${Eigen3_INCLUDE_DIRS})
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(include)
include_directories(munkres-cpp/src)
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# 创建库并包含所有源文件
add_library(cascade_tracker_cpp
    src/kalman.cpp
    src/linear_assignment.cpp
    src/tracker.cpp
    src/type.cpp
    src/utils.cpp
    src/radar_utils.cpp
)

# 链接库
target_link_libraries(cascade_tracker_cpp 
    Eigen3::Eigen
    ${OpenCV_LIBS}
    munkres
)

# 创建示例可执行文件（可选）
# add_executable(example examples/example.cpp)
# target_link_libraries(example cascade_tracker_cpp)