# Pure C++20 real-time Web UI, API Gateway & telemetry server for sparking.
# Zero CUDA dependency: links into dsgb10_rank (rank 0) AND builds standalone sparking_webui / dsgb10_webui + dswebui_test.
cmake_minimum_required(VERSION 3.20)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(sparking_webui_standalone LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
endif()

include(CheckCXXCompilerFlag)
include(CheckLinkerFlag)
find_package(Threads REQUIRED)

option(DSWEBUI_WERROR "Promote strict C++20 security & correctness warnings to errors" ON)
option(DSWEBUI_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
option(DSWEBUI_ANALYZER "Build with GCC -fanalyzer static analysis pass" OFF)

set(DSWEBUI_CXX_FLAGS "")
set(DSWEBUI_LINK_FLAGS "")
set(DSWEBUI_DEFS "CPPHTTPLIB_LISTEN_BACKLOG=128")

function(dswebui_probe_cxx_flag FLAG)
  string(REGEX REPLACE "[^A-Za-z0-9_]" "_" _id "${FLAG}")
  set(CMAKE_REQUIRED_FLAGS "-Werror")
  check_cxx_compiler_flag("${FLAG}" "DSWEBUI_HAS_CXX_${_id}")
  unset(CMAKE_REQUIRED_FLAGS)
  if(DSWEBUI_HAS_CXX_${_id})
    set(_cur "${DSWEBUI_CXX_FLAGS}")
    list(APPEND _cur "${FLAG}")
    set(DSWEBUI_CXX_FLAGS "${_cur}" PARENT_SCOPE)
  endif()
endfunction()

function(dswebui_probe_link_flag FLAG)
  string(REGEX REPLACE "[^A-Za-z0-9_]" "_" _id "${FLAG}")
  check_linker_flag(CXX "${FLAG}" "DSWEBUI_HAS_LINK_${_id}")
  if(DSWEBUI_HAS_LINK_${_id})
    set(_cur "${DSWEBUI_LINK_FLAGS}")
    list(APPEND _cur "${FLAG}")
    set(DSWEBUI_LINK_FLAGS "${_cur}" PARENT_SCOPE)
  endif()
endfunction()

# ---- Strict ISO C++20 compile-time diagnostics ----
foreach(_flag
  -Wall
  -Wextra
  -Wpedantic
  -Wformat=2
  -Wformat-security
  -Wshadow
  -Wconversion
  -Wsign-conversion
  -Wnull-dereference
  -Wundef
  -Wimplicit-fallthrough
  -Wcast-qual
  -Wwrite-strings
  -Wnon-virtual-dtor
  -Woverloaded-virtual
  -Wduplicated-cond
  -Wduplicated-branches
  -Wlogical-op
  -Wtrampolines
  -Warray-bounds=2
  -Wstringop-overflow=4
)
  dswebui_probe_cxx_flag("${_flag}")
endforeach()

if(DSWEBUI_WERROR)
  list(APPEND DSWEBUI_CXX_FLAGS -Werror)
  # GCC 13 libstdc++ <regex> emits an upstream -Wmaybe-uninitialized false positive under -O2/-O3
  # inside /usr/include/c++/13/bits/regex_automaton.h; keep every other warning as a hard error.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    list(APPEND DSWEBUI_CXX_FLAGS -Wno-error=maybe-uninitialized)
  endif()
endif()

# ---- Memory, stack, UB & control-flow hardening (OpenSSF highest tier) ----
foreach(_flag
  -fstack-protector-strong
  -ftrivial-auto-var-init=zero
  -fno-delete-null-pointer-checks
  -fno-strict-overflow
)
  dswebui_probe_cxx_flag("${_flag}")
endforeach()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  dswebui_probe_cxx_flag("-fstack-clash-protection")
  dswebui_probe_cxx_flag("-fno-plt")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    # ARMv8.3+/ARMv9 hardware Pointer Authentication (PAC) + Branch Target Identification (BTI)
    dswebui_probe_cxx_flag("-mbranch-protection=standard")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    # Intel CET IBT + Shadow Stack
    dswebui_probe_cxx_flag("-fcf-protection=full")
  endif()
  # Full libstdc++ STL bounds & precondition checks on every build
  list(APPEND DSWEBUI_DEFS "_GLIBCXX_ASSERTIONS")
  # glibc dynamic object-size FORTIFY_SOURCE=3 on optimized non-sanitizer builds
  if(NOT DSWEBUI_SANITIZE)
    list(APPEND DSWEBUI_CXX_FLAGS "$<$<NOT:$<CONFIG:Debug>>:-U_FORTIFY_SOURCE;-D_FORTIFY_SOURCE=3>")
  endif()
  foreach(_lflag
    -Wl,-z,relro
    -Wl,-z,now
    -Wl,-z,noexecstack
    -Wl,-z,separate-code
    -Wl,--as-needed
  )
    dswebui_probe_link_flag("${_lflag}")
  endforeach()
elseif(APPLE)
  # Apple libc++ extensive runtime bounds & precondition hardening
  list(APPEND DSWEBUI_DEFS "_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_EXTENSIVE")
endif()

if(DSWEBUI_ANALYZER)
  dswebui_probe_cxx_flag("-fanalyzer")
endif()

if(DSWEBUI_SANITIZE)
  list(APPEND DSWEBUI_CXX_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer -fno-optimize-sibling-calls)
  list(APPEND DSWEBUI_LINK_FLAGS -fsanitize=address,undefined)
endif()

function(dswebui_apply_hardening TARGET_NAME IS_EXE)
  set_target_properties(${TARGET_NAME} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
  )
  target_compile_definitions(${TARGET_NAME} PRIVATE ${DSWEBUI_DEFS})
  target_compile_options(${TARGET_NAME} PRIVATE ${DSWEBUI_CXX_FLAGS})
  if(IS_EXE)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      target_link_options(${TARGET_NAME} PRIVATE -pie ${DSWEBUI_LINK_FLAGS})
    else()
      target_link_options(${TARGET_NAME} PRIVATE ${DSWEBUI_LINK_FLAGS})
    endif()
  endif()
endfunction()

add_library(dswebui STATIC
  telemetry_hub.cpp
  webui_server.cpp
)
target_include_directories(dswebui PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(dswebui PUBLIC Threads::Threads)
dswebui_apply_hardening(dswebui FALSE)

add_executable(dsgb10_webui standalone_main.cpp)
target_link_libraries(dsgb10_webui PRIVATE dswebui)
dswebui_apply_hardening(dsgb10_webui TRUE)

add_executable(sparking_webui standalone_main.cpp)
target_link_libraries(sparking_webui PRIVATE dswebui)
dswebui_apply_hardening(sparking_webui TRUE)

add_executable(dswebui_test test_webui.cpp)
target_link_libraries(dswebui_test PRIVATE dswebui)
dswebui_apply_hardening(dswebui_test TRUE)
