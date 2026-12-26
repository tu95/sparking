# The engine: C++20 + CUDA for GB10 (sm_121a) only.
# Each line of work owns one subdirectory with its own CMakeLists.txt; it is picked up when present.
cmake_minimum_required(VERSION 3.28)
if(NOT DEFINED CMAKE_CUDA_COMPILER)
  set(CMAKE_CUDA_COMPILER /usr/local/cuda-13.0/bin/nvcc)
endif()
# Block-scaled MMA needs the arch-specific target: compute_121a/sm_121a (see docs/findings.md#tensor-cores).
set(CMAKE_CUDA_ARCHITECTURES OFF)
project(dsgb10 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Host C++20 security hardening (applied strictly to CXX host units & link step; CUDA device kernels unaffected).
include(CheckCXXCompilerFlag)
include(CheckLinkerFlag)
foreach(_hflag
  -Wformat=2
  -Wformat-security
  -Werror=format-security
  -Werror=return-type
  -fstack-protector-strong
  -ftrivial-auto-var-init=zero
  -fno-delete-null-pointer-checks
  -fno-strict-overflow
)
  string(REGEX REPLACE "[^A-Za-z0-9_]" "_" _hid "${_hflag}")
  set(CMAKE_REQUIRED_FLAGS "-Werror")
  check_cxx_compiler_flag("${_hflag}" "DSGB10_HAS_CXX_${_hid}")
  unset(CMAKE_REQUIRED_FLAGS)
  if(DSGB10_HAS_CXX_${_hid})
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:${_hflag}>)
  endif()
endforeach()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(CMAKE_REQUIRED_FLAGS "-Werror")
  check_cxx_compiler_flag("-fstack-clash-protection" DSGB10_HAS_STACK_CLASH)
  unset(CMAKE_REQUIRED_FLAGS)
  if(DSGB10_HAS_STACK_CLASH)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fstack-clash-protection>)
  endif()
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    check_cxx_compiler_flag("-mbranch-protection=standard" DSGB10_HAS_BRANCH_PROT)
    if(DSGB10_HAS_BRANCH_PROT)
      add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-mbranch-protection=standard>)
    endif()
  endif()
  add_compile_options($<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-U_FORTIFY_SOURCE>)
  add_compile_options($<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-D_FORTIFY_SOURCE=3>)
  add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:_GLIBCXX_ASSERTIONS>)
  foreach(_hlflag -Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack)
    string(REGEX REPLACE "[^A-Za-z0-9_]" "_" _hlid "${_hlflag}")
    check_linker_flag(CXX "${_hlflag}" "DSGB10_HAS_LINK_${_hlid}")
    if(DSGB10_HAS_LINK_${_hlid})
      add_link_options(${_hlflag})
    endif()
  endforeach()
endif()
set(DSGB10_LTO "OFF" CACHE STRING "LTO/static opt mode: OFF, HOST, FULL (device -dlto + host -mcpu=native -flto)")
if(DSGB10_LTO STREQUAL "FULL")
  set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr -lineinfo -Xcompiler -mcpu=native")
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_121a$<COMMA>code=lto_121a>)
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -mcpu=native -flto=auto")
  set(CMAKE_CUDA_FLAGS_RELEASE "-O3")
  set(CMAKE_EXE_LINKER_FLAGS_RELEASE "${CMAKE_EXE_LINKER_FLAGS_RELEASE} -flto=auto")
  add_link_options($<DEVICE_LINK:-dlto> $<DEVICE_LINK:-gencode=arch=compute_121a$<COMMA>code=sm_121a>)
elseif(DSGB10_LTO STREQUAL "HOST")
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_121a,code=sm_121a --expt-relaxed-constexpr -lineinfo -Xcompiler -mcpu=native")
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -mcpu=native -flto=auto")
  set(CMAKE_CUDA_FLAGS_RELEASE "-O3")
  set(CMAKE_EXE_LINKER_FLAGS_RELEASE "${CMAKE_EXE_LINKER_FLAGS_RELEASE} -flto=auto")
else()
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_121a,code=sm_121a --expt-relaxed-constexpr -lineinfo")
  set(CMAKE_CXX_FLAGS_RELEASE "-O3")
  set(CMAKE_CUDA_FLAGS_RELEASE "-O3")
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR})

foreach(dir common weights comm kernels attn dspark engram model webui server tests)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${dir}/CMakeLists.txt)
    add_subdirectory(${dir})
  endif()
endforeach()

# This project's fleet file beside the binaries that read one (dsgb10_rank, ring_test, coll_tests), as
# fleet.conf, where they look by default; run4.sh and service.sh install their FLEET beside the copies
# they run, and --fleet FILE reads another.
foreach(dir server comm model)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/../fleet/homelab.conf ${CMAKE_BINARY_DIR}/${dir}/fleet.conf COPYONLY)
endforeach()
