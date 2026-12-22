cmake_minimum_required(VERSION 3.20)
project(santa_basin_hopper LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SANTA_ENABLE_CUDA "Build the CUDA math-candidate generator" ON)

include(CheckLanguage)
if(SANTA_ENABLE_CUDA)
    check_language(CUDA)
endif()

set(SANTA_SOURCES basin_hopper.cpp)
if(SANTA_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    list(APPEND SANTA_SOURCES math_candidates.cu)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
else()
    list(APPEND SANTA_SOURCES math_candidates_stub.cpp)
endif()

add_executable(santa_basin_hopper ${SANTA_SOURCES})
target_include_directories(santa_basin_hopper PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(santa_basin_hopper PRIVATE
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-O3 -Wall -Wextra -Wpedantic>
)
if(MSVC)
    target_compile_options(santa_basin_hopper PRIVATE /O2 /W4)
endif()

if(SANTA_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
    set_target_properties(santa_basin_hopper PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    target_compile_definitions(santa_basin_hopper PRIVATE SANTA_HAS_CUDA=1)
endif()
