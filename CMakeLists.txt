cmake_minimum_required(VERSION 3.20)
project(Parallel_Computing_Examples C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# CUDA (optional)
# Needs the CUDA Toolkit + an MSVC host compiler (Visual Studio toolchain) on
# Windows. We probe for it so the project still configures on the MinGW
# toolchain (where CUDA is simply skipped).
# ---------------------------------------------------------------------------
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(HAVE_CUDA TRUE)
    set(CMAKE_CUDA_STANDARD 17)
    message(STATUS "CUDA enabled: ${CMAKE_CUDA_COMPILER}")
else()
    set(HAVE_CUDA FALSE)
    message(STATUS "CUDA not available (need CUDA Toolkit + Visual Studio toolchain)")
endif()

# ---------------------------------------------------------------------------
# Pthreads
# MinGW ships winpthreads, so <pthread.h> works there. MSVC has no <pthread.h>,
# so pthread targets are only defined on non-MSVC toolchains.
# ---------------------------------------------------------------------------
find_package(Threads REQUIRED)
if(MSVC)
    set(HAVE_PTHREAD FALSE)
else()
    set(HAVE_PTHREAD TRUE)
endif()

# ---------------------------------------------------------------------------
# MS-MPI (Windows)
# The MS-MPI SDK installer sets MSMPI_INC / MSMPI_LIB64 environment variables.
# ---------------------------------------------------------------------------
set(MSMPI_AVAILABLE FALSE)
if(DEFINED ENV{MSMPI_INC} AND DEFINED ENV{MSMPI_LIB64})
    file(TO_CMAKE_PATH "$ENV{MSMPI_INC}" MSMPI_INCLUDE_DIR)
    file(TO_CMAKE_PATH "$ENV{MSMPI_LIB64}msmpi.lib" MSMPI_LIBRARY)
    if(EXISTS "${MSMPI_LIBRARY}")
        set(MSMPI_AVAILABLE TRUE)
        message(STATUS "MS-MPI found: ${MSMPI_LIBRARY}")
    else()
        message(WARNING "MSMPI_LIB64 set but msmpi.lib not found at ${MSMPI_LIBRARY}")
    endif()
endif()

# Helper: define an MPI example executable (C or C++).
function(add_mpi_example target_name source_file)
    if(NOT MSMPI_AVAILABLE)
        message(WARNING "MS-MPI not available; skipping target ${target_name}")
        return()
    endif()
    add_executable(${target_name} ${source_file})
    target_include_directories(${target_name} PRIVATE "${MSMPI_INCLUDE_DIR}")
    target_link_libraries(${target_name} PRIVATE "${MSMPI_LIBRARY}")
endfunction()

# Helper: define a Pthread example executable.
function(add_pthread_example target_name source_file)
    add_executable(${target_name} ${source_file})
    target_link_libraries(${target_name} PRIVATE Threads::Threads)
endfunction()

# Helper: define a CUDA example executable (RTX 4050 = Ada, compute capability 8.9).
function(add_cuda_example target_name source_file)
    add_executable(${target_name} ${source_file})
    set_target_properties(${target_name} PROPERTIES CUDA_ARCHITECTURES 89)
endfunction()

# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
# --- Konu dosyaları (00_calisma_plani.md sırasıyla) ---
add_mpi_example(mpi_temeller 02_mpi_temeller.c)
add_mpi_example(mpi_kolektif 03_mpi_kolektif.c)
add_mpi_example(mpi_integral_pi 04_mpi_integral_pi.c)
add_mpi_example(mpi_stddev 05_mpi_stddev.c)
add_mpi_example(mpi_dogal 06_mpi_dogal.c)
add_mpi_example(mpi_bol_yonet 07_mpi_bol_yonet.c)
add_mpi_example(mpi_pipeline 08_mpi_pipeline.c)
add_mpi_example(mpi_senkron 09_mpi_senkron.c)
add_mpi_example(mpi_yuk_dengeleme 10_mpi_yuk_dengeleme.c)
add_mpi_example(mpi_moore 11_mpi_moore.c)

if(HAVE_PTHREAD)
    add_pthread_example(pth_temeller 12_pth_temeller.c)
    add_pthread_example(pth_dizi_toplama 13_pth_dizi_toplama.c)
endif()

if(HAVE_CUDA)
    add_cuda_example(cuda_temeller 14_cuda_temeller.cu)
    add_cuda_example(cuda_bellek 15_cuda_bellek.cu)
    add_cuda_example(cuda_matmul 16_cuda_matmul.cu)
    add_cuda_example(cuda_atomics_reduction 17_cuda_atomics_reduction.cu)
    add_cuda_example(cuda_yuk_dengeleme 18_cuda_yuk_dengeleme.cu)
    add_cuda_example(cuda_mini_proje 19_cuda_mini_proje.cu)
endif()
