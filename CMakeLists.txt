# Author: Rajib Dash
cmake_minimum_required(VERSION 3.18)
project(llm_isac_physical VERSION 0.1.0 LANGUAGES CXX)

option(ISAC_BUILD_PYTHON "Build the isac_physical Python module" ON)
option(ISAC_BUILD_TESTS "Build the C++ unit tests" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)

add_library(isac_core STATIC physical/src/dds_generator.cpp)
target_include_directories(isac_core PUBLIC physical/include)
target_link_libraries(isac_core PUBLIC Threads::Threads)
set_target_properties(isac_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(NOT MSVC)
  target_compile_options(isac_core PRIVATE -Wall -Wextra -Wpedantic)
  # Finite-math complex multiplication; the engine never relies on NaN/Inf semantics.
  target_compile_options(isac_core PUBLIC -fno-math-errno -ffinite-math-only)
endif()

if(ISAC_BUILD_PYTHON)
  find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG QUIET)
  if(NOT pybind11_FOUND)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
      OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
      COMMAND_ERROR_IS_FATAL ANY)
    find_package(pybind11 CONFIG REQUIRED)
  endif()
  pybind11_add_module(isac_physical physical/src/pybind_wrapper.cpp)
  target_link_libraries(isac_physical PRIVATE isac_core)
  install(TARGETS isac_physical LIBRARY DESTINATION .)
  install(DIRECTORY configs DESTINATION aimlops)  # defaults for the installed CLI
endif()

if(ISAC_BUILD_TESTS)
  enable_testing()
  find_package(GTest CONFIG QUIET)
  if(NOT GTest_FOUND)
    include(FetchContent)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_Declare(googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz)
    FetchContent_MakeAvailable(googletest)
  endif()
  include(GoogleTest)
  foreach(name test_channel_squint test_dds_fft)
    add_executable(${name} physical/tests/${name}.cpp)
    target_link_libraries(${name} PRIVATE isac_core GTest::gtest_main)
    gtest_discover_tests(${name})
  endforeach()
endif()
