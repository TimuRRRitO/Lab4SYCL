cmake_minimum_required(VERSION 3.20)
project(Lab4SYCL LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(WIN32)
    set(CMAKE_CXX_COMPILER "icx-cl")
else()
    set(CMAKE_CXX_COMPILER "icpx")
endif()

add_executable(Lab4SYCL Lab4SYCL.cpp)

target_compile_options(Lab4SYCL PRIVATE 
    -fsycl
    $<$<CONFIG:Release>:-O2>
)

target_link_options(Lab4SYCL PRIVATE 
    -fsycl
)

if(WIN32)
    target_link_libraries(Lab4SYCL PRIVATE sycl7)
endif()