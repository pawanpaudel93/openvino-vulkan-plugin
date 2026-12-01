# Cross build for Linux arm64 with Ubuntu 24.04's aarch64-linux-gnu-g++ 13 (needs glibc >= 2.38 and GCC 13+ libstdc++
# on the target, e.g. Debian 13 trixie).
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
