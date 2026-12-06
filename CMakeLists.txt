cmake_minimum_required(VERSION 3.18)
project(ir_editor_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

set(MOTIONCAM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/motioncam-decoder")

add_library(motioncam_decoder STATIC
    "${MOTIONCAM_DIR}/lib/Decoder.cpp"
    "${MOTIONCAM_DIR}/lib/RawData.cpp"
    "${MOTIONCAM_DIR}/lib/RawData_Legacy.cpp"
)
target_include_directories(motioncam_decoder PUBLIC
    "${MOTIONCAM_DIR}/lib/include"
    "${MOTIONCAM_DIR}/thirdparty"
)
target_compile_options(motioncam_decoder PRIVATE -O3)

pybind11_add_module(_mcraw_native MODULE
    cpp/mcraw_native.cpp
)
target_link_libraries(_mcraw_native PRIVATE motioncam_decoder)
target_compile_options(_mcraw_native PRIVATE -O3 -Wall -Wextra)

install(TARGETS _mcraw_native LIBRARY DESTINATION ir_editor)
