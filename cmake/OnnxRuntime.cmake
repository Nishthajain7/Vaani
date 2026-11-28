# Locate or fetch the ONNX Runtime C/C++ API (headers + native library).
#
# Defines the INTERFACE target `vaani_onnxruntime` (include dir + native
# library). Include this module from the top-level CMakeLists:
#
#   include(cmake/OnnxRuntime.cmake)
#   target_link_libraries(vaani_runtime PRIVATE vaani_onnxruntime)
#
# Inputs (cache variables):
#   VAANI_ONNXRUNTIME_ROOT     Path to an existing ONNX Runtime install
#                              (directory containing include/ and lib/).
#                              When set, no download happens.
#   VAANI_ONNXRUNTIME_VERSION  Version to fetch from NuGet (default 1.32.0).
#
# The default fetch source is the official NuGet package
# `microsoft.ml.onnxruntime`, which ships the C/C++ headers and the native
# library for every platform. The package is ~180 MB; only the headers and
# the host-rid native library are extracted into the build tree.

if(TARGET vaani_onnxruntime)
  return()
endif()

set(VAANI_ONNXRUNTIME_VERSION "1.32.0" CACHE STRING
    "ONNX Runtime version (NuGet microsoft.ml.onnxruntime)")

# Host platform → NuGet runtime identifier + native subdirectory.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
  set(VAANI_ORT_RID "linux-x64")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
  set(VAANI_ORT_RID "linux-arm64")
else()
  message(FATAL_ERROR
    "Unsupported host '${CMAKE_SYSTEM_PROCESSOR}'. Android/macOS/Windows "
    "builds need a prebuilt ONNX Runtime: set "
    "-DVAANI_ONNXRUNTIME_ROOT=<dir containing include/ and lib/>")
endif()

set(_ORT_INSTALL_DIR "${CMAKE_BINARY_DIR}/_deps/onnxruntime-${VAANI_ONNXRUNTIME_VERSION}-${VAANI_ORT_RID}")
set(_ORT_LIB_DIR "${_ORT_INSTALL_DIR}/lib")

if(NOT VAANI_ONNXRUNTIME_ROOT)
  set(_ORT_MARKER "${_ORT_INSTALL_DIR}/include/onnxruntime_cxx_api.h")
  if(NOT EXISTS "${_ORT_MARKER}")
    set(_ORT_NUPKG "${CMAKE_BINARY_DIR}/_deps/microsoft.ml.onnxruntime.${VAANI_ONNXRUNTIME_VERSION}.nupkg")
    set(_ORT_URL "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${VAANI_ONNXRUNTIME_VERSION}/microsoft.ml.onnxruntime.${VAANI_ONNXRUNTIME_VERSION}.nupkg")
    message(STATUS "onnxruntime: fetching ${VAANI_ONNXRUNTIME_VERSION} (${VAANI_ORT_RID}) from NuGet (~180 MB)")
    file(DOWNLOAD "${_ORT_URL}" "${_ORT_NUPKG}"
         STATUS _ort_status
         TLS_VERIFY ON
         TIMEOUT 900)
    list(GET _ort_status 0 _ort_code)
    list(GET _ort_status 1 _ort_message)
    if(NOT _ort_code EQUAL 0)
      file(REMOVE "${_ORT_NUPKG}")
      message(FATAL_ERROR
        "Failed to download ONNX Runtime from ${_ORT_URL}: ${_ort_message}. "
        "Download it manually and configure with "
        "-DVAANI_ONNXRUNTIME_ROOT=<dir containing include/ and lib/>.")
    endif()

    file(MAKE_DIRECTORY "${_ORT_INSTALL_DIR}")
    file(MAKE_DIRECTORY "${_ORT_INSTALL_DIR}/include")
    file(MAKE_DIRECTORY "${_ORT_INSTALL_DIR}/lib")

    # Selective extraction when a zip tool is available keeps the build tree
    # at ~36 MB instead of the full package contents.
    find_program(VAANI_UNZIP_PROGRAM NAMES unzip 7z bsdtar)
    if(VAANI_UNZIP_PROGRAM)
      message(STATUS "onnxruntime: extracting headers + native library (${VAANI_UNZIP_PROGRAM})")
      file(REMOVE_RECURSE "${CMAKE_BINARY_DIR}/_deps/onnxruntime-partial")
      execute_process(
        COMMAND "${VAANI_UNZIP_PROGRAM}" -o "${_ORT_NUPKG}"
                "build/native/include/*" "runtimes/${VAANI_ORT_RID}/native/*"
                -d "${CMAKE_BINARY_DIR}/_deps/onnxruntime-partial"
        RESULT_VARIABLE _ort_unzip_result
        OUTPUT_QUIET ERROR_QUIET)
      if(NOT _ort_unzip_result EQUAL 0)
        message(FATAL_ERROR "Failed to extract ONNX Runtime headers (unzip error ${_ort_unzip_result})")
      endif()
      # Normalize the nupkg layout (build/native/include + runtimes/<rid>/native)
      # into the install layout (include/ + lib/).
      file(COPY "${CMAKE_BINARY_DIR}/_deps/onnxruntime-partial/build/native/include"
           DESTINATION "${_ORT_INSTALL_DIR}")
      file(COPY "${CMAKE_BINARY_DIR}/_deps/onnxruntime-partial/runtimes/${VAANI_ORT_RID}/native"
           DESTINATION "${_ORT_INSTALL_DIR}/lib")
      file(REMOVE_RECURSE "${CMAKE_BINARY_DIR}/_deps/onnxruntime-partial")
    else()
      message(STATUS "onnxruntime: extracting package (full contents, no zip tool found)")
      file(ARCHIVE_EXTRACT INPUT "${_ORT_NUPKG}" DESTINATION "${CMAKE_BINARY_DIR}/_deps/onnxruntime-extract")
      file(COPY "${CMAKE_BINARY_DIR}/_deps/onnxruntime-extract/build/native/include"
           DESTINATION "${_ORT_INSTALL_DIR}")
      file(COPY "${CMAKE_BINARY_DIR}/_deps/onnxruntime-extract/runtimes/${VAANI_ORT_RID}/native"
           DESTINATION "${_ORT_INSTALL_DIR}/lib")
    endif()

    # The nupkg is only needed at configure time; keep the extracted files.
    file(REMOVE "${_ORT_NUPKG}")
  endif()

  # Must run on every auto-fetch configure, not just after a download: CI
  # restores build/_deps from cache, and cache hits skip the download block
  # above — while CMake cache variables never come from the file system.
  set(VAANI_ONNXRUNTIME_ROOT "${_ORT_INSTALL_DIR}" CACHE PATH
      "ONNX Runtime install root (auto-fetched into the build tree)"
      FORCE)
endif()

set(_ORT_INCLUDE_DIR "${VAANI_ONNXRUNTIME_ROOT}/include")
set(_ORT_LIB_DIR "${VAANI_ONNXRUNTIME_ROOT}/lib")

# The nupkg native library lands under lib/native/; flatten it to lib/ so the
# layout matches a CMake-style install tree (include/ + lib/). This runs on
# every configure so trees extracted by older module versions get normalized
# too, and it is a no-op for clean or manually installed trees.
file(GLOB _ORT_NESTED_LIBS "${_ORT_LIB_DIR}/native/*")
foreach(_nested IN LISTS _ORT_NESTED_LIBS)
  file(COPY "${_nested}" DESTINATION "${_ORT_LIB_DIR}")
endforeach()
file(REMOVE_RECURSE "${_ORT_LIB_DIR}/native")

foreach(_candidate
    "${_ORT_LIB_DIR}/libonnxruntime.so"
    "${VAANI_ONNXRUNTIME_ROOT}/runtimes/${VAANI_ORT_RID}/native/libonnxruntime.so"
    "${VAANI_ONNXRUNTIME_ROOT}/lib/native/libonnxruntime.so")
  if(EXISTS "${_candidate}")
    get_filename_component(_ORT_NATIVE_DIR "${_candidate}" DIRECTORY)
    set(_ORT_LIB_PATH "${_candidate}")
    break()
  endif()
endforeach()

if(NOT _ORT_LIB_PATH OR NOT EXISTS "${_ORT_INCLUDE_DIR}/onnxruntime_cxx_api.h")
  message(FATAL_ERROR
    "ONNX Runtime C/C++ not found under '${VAANI_ONNXRUNTIME_ROOT}'. "
    "Expected include/onnxruntime_cxx_api.h and libonnxruntime.so. Use "
    "-DVAANI_ONNXRUNTIME_ROOT=<dir containing include/ and lib/>.")
endif()

# The native library carries SONAME libonnxruntime.so.1; the NuGet package
# ships only the unversioned file, so ensure the SONAME symlink exists next
# to it (build tree and install step both depend on it).
if(_ORT_LIB_PATH)
  file(REMOVE "${_ORT_NATIVE_DIR}/libonnxruntime.so.1")   # drop stale/dangling
  file(CREATE_LINK "libonnxruntime.so"
       "${_ORT_NATIVE_DIR}/libonnxruntime.so.1" SYMBOLIC)
endif()

message(STATUS "onnxruntime ${VAANI_ONNXRUNTIME_VERSION}: ${_ORT_INCLUDE_DIR} + ${_ORT_LIB_PATH}")

add_library(vaani_onnxruntime INTERFACE)
target_include_directories(vaani_onnxruntime INTERFACE "${_ORT_INCLUDE_DIR}")
target_link_libraries(vaani_onnxruntime INTERFACE "${_ORT_LIB_PATH}")

# Install rules so `cmake --install` ships the native dependency next to the
# runtime; the installed library resolves it via RPATH $ORIGIN/../lib.
install(FILES
  "${_ORT_INCLUDE_DIR}/onnxruntime_c_api.h"
  "${_ORT_INCLUDE_DIR}/onnxruntime_cxx_api.h"
  "${_ORT_INCLUDE_DIR}/onnxruntime_cxx_inline.h"
  DESTINATION include/onnxruntime)
install(FILES "${_ORT_LIB_PATH}" DESTINATION lib OPTIONAL)
if(_ORT_LIB_PATH)
  install(FILES "${_ORT_NATIVE_DIR}/libonnxruntime.so.1" DESTINATION lib OPTIONAL)
endif()