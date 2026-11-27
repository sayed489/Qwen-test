cmake_minimum_required(VERSION 3.22.1)
project("qwen4bit_engine" LANGUAGES CXX)

add_library(qwen4bit_engine SHARED
    qwen4bit_engine.cpp
)

target_compile_features(qwen4bit_engine PRIVATE cxx_std_17)
target_compile_options(qwen4bit_engine PRIVATE
    -O3
    -ffast-math
    -fno-exceptions
    -fno-rtti
    -Wall
)

find_library(log-lib log)
target_link_libraries(qwen4bit_engine
    ${log-lib}
    m
)
