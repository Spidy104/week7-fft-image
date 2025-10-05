cmake_minimum_required(VERSION 3.16)
project(cpp)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(PkgConfig REQUIRED)
find_package(X11 REQUIRED)
pkg_check_modules(FFTW3 REQUIRED IMPORTED_TARGET fftw3)
find_package(GTest REQUIRED)

enable_testing()
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

add_compile_options(-Wall -Wextra -Wpedantic)

# Function to apply common compile definitions
function(apply_cimg_headless target)
    target_compile_definitions(${target} PRIVATE cimg_display=0)
endfunction()

# Main app
add_executable(fft_image_cimg fft_image_cimg.cpp)
target_link_libraries(fft_image_cimg PRIVATE PkgConfig::FFTW3 X11::X11)
apply_cimg_headless(fft_image_cimg)

# Tests
add_executable(test_masks tests/test_masks.cpp)
target_link_libraries(test_masks PRIVATE GTest::gtest GTest::gtest_main)
apply_cimg_headless(test_masks)

add_executable(test_fft tests/test_fft.cpp)
target_link_libraries(test_fft PRIVATE GTest::gtest GTest::gtest_main PkgConfig::FFTW3)
apply_cimg_headless(test_fft)

add_executable(test_filtering tests/test_filtering.cpp)
target_link_libraries(test_filtering PRIVATE GTest::gtest GTest::gtest_main PkgConfig::FFTW3)
apply_cimg_headless(test_filtering)

add_executable(test_fftshift_odd tests/test_fftshift_odd.cpp)
target_link_libraries(test_fftshift_odd PRIVATE GTest::gtest GTest::gtest_main)
apply_cimg_headless(test_fftshift_odd)

# Register tests
add_test(NAME MaskTest COMMAND test_masks)
add_test(NAME FFTTest COMMAND test_fft)
add_test(NAME FilteringTest COMMAND test_filtering)
add_test(NAME FFTShiftOddTest COMMAND test_fftshift_odd)
