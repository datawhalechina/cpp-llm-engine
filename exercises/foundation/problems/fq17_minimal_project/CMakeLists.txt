cmake_minimum_required(VERSION 3.20)
project(fq17_minimal_project LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(foundation_engine src/engine.cpp)
target_compile_features(foundation_engine PUBLIC cxx_std_17)
target_include_directories(foundation_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(engine_demo app/main.cpp)

add_executable(engine_test tests/engine_test.cpp)
# TODO: fq17-link: link both executables to foundation_engine.

enable_testing()
add_test(NAME fq17_minimal_project COMMAND engine_test)
set_tests_properties(fq17_minimal_project PROPERTIES TIMEOUT 10)
