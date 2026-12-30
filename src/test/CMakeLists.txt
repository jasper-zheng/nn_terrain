# Tests that run the externals' real code against a stand-in for Max. macOS only.
# This is a separate project from src/CMakeLists.txt. Run it with src/test/run.sh.
cmake_minimum_required(VERSION 3.19)
project(nn_terrain_test CXX)

set(NN_TERRAIN_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "The src folder to test, e.g. another checkout to compare with")
set(RECORD_SANITIZER "" CACHE STRING "thread or address, to run the record tests under a sanitizer")

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo) # defines NDEBUG, as the installed externals do
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Torch REQUIRED)
enable_testing()

set(MAXMSP "${NN_TERRAIN_SOURCE}/frontend/maxmsp")
set(MIN_API "${CMAKE_CURRENT_SOURCE_DIR}/../frontend/maxmsp/min-api")
set(MAX_SDK "${MIN_API}/max-sdk-base/c74support")

# Min's own mock of the Max kernel. fake_max.h replaces the parts of it that do nothing.
add_library(max_mock SHARED "${MIN_API}/test/mock/c74_mock.cpp")
target_include_directories(max_mock PRIVATE "${MIN_API}/test/mock")
target_compile_options(max_mock PRIVATE -w)

add_library(max_host INTERFACE)
target_include_directories(max_host INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}" "${MIN_API}/include" "${MIN_API}/test" "${MIN_API}/max-sdk-base"
    "${MAX_SDK}" "${MAX_SDK}/max-includes" "${MAX_SDK}/msp-includes" "${MAX_SDK}/jit-includes")
target_compile_definitions(max_host INTERFACE MIN_TEST MAC_VERSION)
target_compile_options(max_host INTERFACE -w)
target_link_libraries(max_host INTERFACE max_mock "-framework CoreFoundation")
target_link_options(max_host INTERFACE "-Wl,-undefined,dynamic_lookup")

file(GLOB BACKEND_SOURCES CONFIGURE_DEPENDS "${NN_TERRAIN_SOURCE}/backend/*.cpp")
add_library(test_backend STATIC ${BACKEND_SOURCES})
target_link_libraries(test_backend PUBLIC ${TORCH_LIBRARIES})
target_compile_options(test_backend PUBLIC -w -Wno-invalid-specialization)

# add_external_test(<target> <test file> <external's source file> [libraries...])
# Every TEST(name) in the test file becomes the ctest test <target>.<name>.
function(add_external_test target test_file external)
    add_executable(${target} ${test_file})
    target_compile_definitions(${target} PRIVATE "EXTERNAL_SOURCE=\"${MAXMSP}/${external}\"")
    target_link_libraries(${target} PRIVATE max_host ${ARGN})
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${test_file})
    file(STRINGS ${test_file} declarations REGEX "^TEST\\(")
    foreach(declaration ${declarations})
        string(REGEX REPLACE "^TEST\\(([a-z0-9_]+)\\).*" "\\1" name "${declaration}")
        add_test(NAME ${target}.${name} COMMAND ${target} ${name})
        set_tests_properties(${target}.${name} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77 ENVIRONMENT OMP_NUM_THREADS=2)
    endforeach()
endfunction()

add_external_test(record record_test.cpp nn.terrain.record/nn.terrain.record.cpp)
if (RECORD_SANITIZER)
    target_compile_options(record PRIVATE -fsanitize=${RECORD_SANITIZER})
    target_link_options(record PRIVATE -fsanitize=${RECORD_SANITIZER})
endif()

add_external_test(encode encode_test.cpp nn.terrain.encode/nn.terrain.encode.cpp test_backend)
target_compile_definitions(encode PRIVATE "REAL_ENCODER=\"${CMAKE_CURRENT_SOURCE_DIR}/../../help/percussion.ts\"")

add_external_test(terrain terrain_test.cpp nn.terrain_tilde/nn.terrain_tilde.cpp test_backend)
target_compile_definitions(terrain PRIVATE TERRAIN_CLASS=nn_terrain "TERRAIN_NAME=\"nn.terrain~\"")
add_external_test(mc_terrain terrain_test.cpp mc.nn.terrain_tilde/mc.nn.terrain_tilde.cpp test_backend)
target_compile_definitions(mc_terrain PRIVATE TERRAIN_CLASS=mc_nn_terrain "TERRAIN_NAME=\"mc.nn.terrain~\"" TERRAIN_IS_MC)
add_external_test(mcs_terrain terrain_test.cpp mcs.nn.terrain_tilde/mcs.nn.terrain_tilde.cpp test_backend)
target_compile_definitions(mcs_terrain PRIVATE TERRAIN_CLASS=mcs_nn_terrain "TERRAIN_NAME=\"mcs.nn.terrain~\"" TERRAIN_IS_MCS)
