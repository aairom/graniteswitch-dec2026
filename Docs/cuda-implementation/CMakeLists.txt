cmake_minimum_required(VERSION 3.24)
project(granite_switch_cuda LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Target GPUs. Granite Switch is served in bfloat16, which needs compute capability 8.0 or newer.
# 80 = A100, 86 = RTX 30xx/A10, 89 = L4/L40S/RTX 40xx, 90 = H100/H200.
# Add 100 / 120 for Blackwell once your toolkit supports them. Use "native" to build for the local GPU.
set(GS_CUDA_ARCHS "80;86;89;90" CACHE STRING "CUDA architectures (semicolon separated, or 'native')")
option(GS_BUILD_CUDA "Build the CUDA targets (needs the CUDA toolkit)" ON)

include(CTest)

# --- Header-only math + CPU reference test: always built, needs no GPU ---------------------------
add_library(gs_expand INTERFACE)
target_include_directories(gs_expand INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(gs_reference_test tests/reference_test.cpp)
target_link_libraries(gs_reference_test PRIVATE gs_expand)
target_compile_options(gs_reference_test PRIVATE -Wall -Wextra -Werror)
add_test(NAME reference_cpu COMMAND gs_reference_test)

# --- CUDA targets: built only when a CUDA compiler is found --------------------------------------
set(GS_HAVE_CUDA OFF)
if(GS_BUILD_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    set(GS_HAVE_CUDA ON)
  else()
    message(STATUS "No CUDA compiler found: building the CPU reference test only.")
  endif()
endif()

if(GS_HAVE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  if(GS_CUDA_ARCHS STREQUAL "native")
    set(CMAKE_CUDA_ARCHITECTURES native)
  else()
    set(CMAKE_CUDA_ARCHITECTURES ${GS_CUDA_ARCHS})
  endif()
  find_package(CUDAToolkit REQUIRED)

  add_library(gs_expand_cuda STATIC src/switched_expand.cu)
  target_link_libraries(gs_expand_cuda PUBLIC gs_expand CUDA::cudart)

  add_executable(gs_device_probe src/device_probe.cu)
  target_link_libraries(gs_device_probe PRIVATE CUDA::cudart)

  add_executable(gs_selftest src/selftest.cu)
  target_link_libraries(gs_selftest PRIVATE gs_expand_cuda)

  # These two need a visible GPU, so they are registered but labelled; CI without a GPU can skip them:
  #   ctest -LE gpu
  add_test(NAME selftest_gpu COMMAND gs_selftest)
  set_tests_properties(selftest_gpu PROPERTIES LABELS gpu)

  install(TARGETS gs_device_probe gs_selftest RUNTIME DESTINATION bin)
endif()
