cmake_minimum_required(VERSION 3.27)
project(mflux_row_split LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind 3.1 CONFIG REQUIRED)
find_package(MLX CONFIG REQUIRED)

nanobind_add_module(_mflux_row_split NB_STATIC FREE_THREADED NOMINSIZE NB_DOMAIN mlx row_split.cpp)
target_link_libraries(_mflux_row_split PRIVATE mlx "-framework Accelerate")
