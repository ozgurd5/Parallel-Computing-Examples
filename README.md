# Parallel Computing — Examples

> Runnable examples for a **Parallel Computing** course — **MPI**, **Pthreads** and **CUDA** —
> written in C/CUDA and built with **CLion + CMake** on Windows. Each topic is a single numbered
> file with a short theory header, followed by demo/problem functions called in order from `main`.

> 🇹🇷 **Language note:** This repository is a Turkish university course project. The **theory
> headers, code comments, output (`printf`) text and the `.md` documents are in Turkish**; only
> identifiers (variable/function names) and the MPI/CUDA/Pthreads API are in English. This README
> is the only English document, kept for international readers.

---

## Overview

This repo covers every topic of the course with **runnable examples**. Each topic is a **single
numbered file** (`02`…`19`) with a Turkish theory block at the top; working code lives in the
numbered files, prose explanations in the `.md` files. Order: **MPI → Pthreads → CUDA**.

## Documents (`.md`, in Turkish)

| File | Content |
|---|---|
| `00_calisma_plani.md` | Study plan + source/exercise coverage map |
| `01_temel_kavramlar.md` | Pure theory (no code: Flynn, Amdahl, scalability) |
| `genel_ozet.md` | Verbal + short-example summary of all topics (exam review) |
| `genel_notlar.md` | Detailed API/syntax reference (MPI/Pthreads/CUDA, from scratch) |
| `CLAUDE.md` | Project rules (style, scope, build) |

## Contents (source files)

**MPI** (MinGW profile, via `mpiexec`)
- `02_mpi_temeller.c` — Send/Recv, tag, status, non-blocking, Ssend
- `03_mpi_kolektif.c` — Bcast/Scatter/Gather/Reduce/Allgather/Alltoall/Scan/Barrier + Lab/Explore
- `04_mpi_integral_pi.c` — π via numerical integration (manual → collective)
- `05_mpi_stddev.c` — standard deviation (midterm Q1)
- `06_mpi_dogal.c` — natural parallelism: Mandelbrot, Monte Carlo, image shift
- `07_mpi_bol_yonet.c` — divide & conquer: bucket sort, integral, N-body
- `08_mpi_pipeline.c` — pipeline: summation, insertion sort, sieve, back-substitution
- `09_mpi_senkron.c` — barrier, prefix-sum, Jacobi, heat distribution, Game of Life
- `10_mpi_yuk_dengeleme.c` — central work pool + termination detection
- `11_mpi_moore.c` — shortest path (Moore): serial + parallel

**Pthreads** (MinGW profile, run directly)
- `12_pth_temeller.c` — mutex, condition variable, race condition, trylock
- `13_pth_dizi_toplama.c` — lock-based array summation

**CUDA** (Visual Studio profile, run directly)
- `14_cuda_temeller.cu` — kernel, indexing, vector add, grid-stride
- `15_cuda_bellek.cu` — shared memory, `__syncthreads`, cudaEvent timing
- `16_cuda_matmul.cu` — matrix multiply, naive vs tiled
- `17_cuda_atomics_reduction.cu` — histogram (atomicAdd) + reduction
- `18_cuda_yuk_dengeleme.cu` — static vs dynamic (atomic queue) load balancing
- `19_cuda_mini_proje.cu` — Mandelbrot, CPU vs GPU

The `resources/` folder holds the course's 19 sources (PDF + notebooks, in Turkish).

## Requirements

- **CLion** (bundled **MinGW** toolchain) — for MPI and Pthreads
- **MS-MPI** (Runtime + SDK) — located via the `MSMPI_INC` / `MSMPI_LIB64` environment variables
- **CUDA Toolkit** + **Visual Studio 2022** (C++ workload / MSVC) — for CUDA only

## Build & Run (CLion)

**Reload** CMake once. Targets are split across two toolchain profiles:

**MinGW profile (`Debug`) — MPI + Pthreads**
- **Pthreads:** select the target and ▶ Run directly.
- **MPI:** Run config → Executable = `C:\Program Files\Microsoft MPI\Bin\mpiexec.exe`,
  Program arguments = `-n 8 <target>.exe`, Working directory = `cmake-build-debug`.

**Visual Studio profile (`VS-CUDA`) — CUDA**
- Settings → Toolchains → Visual Studio; CMake → new profile (Toolchain: Visual Studio).
- Select the CUDA target and ▶ Run directly. (Pthread targets are hidden in this profile, and CUDA
  targets are hidden in the MinGW profile — each technology builds in its own profile.)
