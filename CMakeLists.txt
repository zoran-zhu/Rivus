cmake_minimum_required(VERSION 3.20)
project(rivus VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(RIVUS_WITH_MOONCAKE "Build MooncakeRdmaBackend against upstream mooncake-transfer-engine" OFF)
option(RIVUS_BUILD_PYTHON "Build rivus._C pybind11 extension" OFF)
option(RIVUS_BUILD_TESTS "Build C++ unit tests" ON)

set(MOONCAKE_INCLUDE_DIR "" CACHE PATH "Path to Mooncake transfer-engine include directory")
set(MOONCAKE_LIBRARY "" CACHE FILEPATH "Path to libtransfer_engine shared/static library")

find_package(Threads REQUIRED)

# Pure C++ core data plane (zero Mooncake or inference-engine coupling).
set(RIVUS_CORE_SOURCES
    src/core/copy.cpp
    src/core/direct_push.cpp
    src/core/gather_push.cpp
    src/core/hardware_profile.cpp
    src/core/rail.cpp
    src/core/rpc_server.cpp
    src/core/transport_runtime.cpp
)

add_library(rivus_core STATIC ${RIVUS_CORE_SOURCES})
target_include_directories(rivus_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(rivus_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
target_compile_options(rivus_core PRIVATE
    -Wall -Wextra -Wpedantic -Wno-unused-parameter
)

# Public aggregate target: links Mooncake backend when enabled.
add_library(rivus INTERFACE)
target_link_libraries(rivus INTERFACE rivus_core)

if(RIVUS_WITH_MOONCAKE)
    if(NOT MOONCAKE_INCLUDE_DIR)
        find_path(MOONCAKE_INCLUDE_DIR
            NAMES transfer_engine.h
            PATH_SUFFIXES include mooncake mooncake-transfer-engine/include
        )
    endif()
    if(NOT MOONCAKE_LIBRARY)
        find_library(MOONCAKE_LIBRARY
            NAMES transfer_engine
            PATH_SUFFIXES lib lib64
        )
    endif()
    if(NOT MOONCAKE_INCLUDE_DIR OR NOT MOONCAKE_LIBRARY)
        message(FATAL_ERROR
            "RIVUS_WITH_MOONCAKE=ON requires MOONCAKE_INCLUDE_DIR and MOONCAKE_LIBRARY")
    endif()
    add_library(rivus_mooncake STATIC src/backends/mooncake/mooncake.cpp)
    target_include_directories(rivus_mooncake PRIVATE ${MOONCAKE_INCLUDE_DIR})
    target_link_libraries(rivus_mooncake PUBLIC rivus_core ${MOONCAKE_LIBRARY})
    target_compile_definitions(rivus_mooncake PUBLIC RIVUS_WITH_MOONCAKE=1)
    target_compile_options(rivus_mooncake PRIVATE -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(rivus INTERFACE rivus_mooncake)
endif()

if(RIVUS_BUILD_PYTHON)
    set(PYBIND11_FINDPYTHON ON)
    find_package(pybind11 REQUIRED)
    pybind11_add_module(_C src/bindings/pybind.cpp)
    target_link_libraries(_C PRIVATE rivus)
    target_compile_options(_C PRIVATE -Wall -Wextra -Wno-unused-parameter)
    set_target_properties(_C PROPERTIES
        OUTPUT_NAME "_C"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python/rivus"
    )
endif()

if(RIVUS_BUILD_TESTS)
    enable_testing()
    find_package(GTest QUIET)
    if(GTest_FOUND)
        set(RIVUS_TEST_LIBS GTest::gtest_main)
    else()
        include(FetchContent)
        FetchContent_Declare(
            googletest
            URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
        )
        FetchContent_MakeAvailable(googletest)
        set(RIVUS_TEST_LIBS gtest_main)
    endif()

    function(rivus_add_test name source)
        cmake_parse_arguments(ARG "WHITEBOX" "" "" ${ARGN})
        add_executable(${name} ${source})
        if(ARG_WHITEBOX)
            target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        endif()
        target_link_libraries(${name} PRIVATE rivus_core ${RIVUS_TEST_LIBS})
        target_compile_options(${name} PRIVATE -Wall -Wextra -Wno-unused-parameter)
        add_test(NAME ${name} COMMAND ${name})
    endfunction()

    rivus_add_test(test_kv_gather tests/cpp/test_kv_gather.cpp WHITEBOX)
    rivus_add_test(test_gather_buffer_pool tests/cpp/test_gather_buffer_pool.cpp WHITEBOX)
    rivus_add_test(test_rate_controller tests/cpp/test_rate_controller.cpp WHITEBOX)
    rivus_add_test(test_hardware_profile tests/cpp/test_hardware_profile.cpp)
    rivus_add_test(test_transport_runtime tests/cpp/test_transport_runtime.cpp)
    rivus_add_test(test_rpc_server tests/cpp/test_rpc_server.cpp)
endif()
