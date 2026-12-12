cmake_minimum_required(VERSION 3.20)
project(fq04_cmake_ctest LANGUAGES CXX)

add_library(fq04_arithmetic src/arithmetic.cpp)
target_compile_features(fq04_arithmetic PUBLIC cxx_std_17)
target_include_directories(fq04_arithmetic PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(fq04_demo app/main.cpp)
target_link_libraries(fq04_demo PRIVATE fq04_arithmetic)
add_executable(fq04_test tests/arithmetic_test.cpp)
target_link_libraries(fq04_test PRIVATE fq04_arithmetic)

enable_testing()
add_test(NAME fq04_cmake_ctest COMMAND fq04_test)
set_tests_properties(fq04_cmake_ctest PROPERTIES TIMEOUT 10)
