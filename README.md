# SIMD Performance Optimization

## Overview

A C++ benchmarking project investigating the performance benefits of Single Instruction Multiple Data (SIMD) using Streaming SIMD Extensions (SSE) on an x86 processor.

The project compares traditional scalar implementations with explicit SIMD vectorization using 128-bit registers, processing four 32-bit floating-point values simultaneously.

## Implemented Operations

- Vector-Vector Dot Product.
- Matrix-Vector Multiplication.
- Matrix-Matrix Multiplication.
- Baseline SIMD framework experiment.

## Technologies

- C++
- SSE Intrinsics
- SIMD
- x86 Architecture
- GCC
- MSYS2 UCRT64

## Experimental Environment

- Processor: Intel Core i5-11500H
- CPU: 6 cores / 12 logical processors
- RAM: 16 GB
- Compiler: GCC 16.2.0
- Compiler flags: `-O0 -msse3`
- SIMD register width: 128 bits
- Data type: 32-bit floating point

## Performance Results

| Input Size | Vector-Vector | Matrix-Vector | Matrix-Matrix |
|---|---:|---:|---:|
| 128 | 1.6756x | 1.8505x | 1.6664x |
| 256 | 1.7569x | 2.0006x | 1.6284x |
| 512 | 1.8658x | 2.0057x | 1.6537x |

## Key Findings

- SIMD improved performance across all tested operations and input sizes.
- Matrix-vector multiplication achieved the highest measured speedup of 2.0057x.
- All nine reported experiments passed correctness verification.
- Practical speedup depends on memory access, load/store operations, loop overhead, and processor architecture.

## Project Structure

- `simd.cpp` — Baseline SIMD framework.
- `vector_vector.cpp` — Vector dot product benchmark.
- `matrix_vector.cpp` — Matrix-vector multiplication benchmark.
- `matrix_matrix.cpp` — Matrix-matrix multiplication benchmark.

## Compilation

Compile using GCC on an SSE3-compatible x86 system:

- `g++ -O0 -msse3 simd.cpp -o simd.exe`
- `g++ -O0 -msse3 vector_vector.cpp -o vector_vector.exe`
- `g++ -O0 -msse3 matrix_vector.cpp -o matrix_vector.exe`
- `g++ -O0 -msse3 matrix_matrix.cpp -o matrix_matrix.exe`

## Academic Project

Developed as part of the Computer Architecture II course, adapting the supplied SIMD framework to investigate explicit vectorization and numerical computing performance.

Reported results apply to the tested hardware, compiler configuration, and input data. The original course experiment used binary-valued inputs. Dot-product functions now preserve fractional values and handle trailing elements safely.

## Benchmark visualization

![Recorded SIMD speedup](docs/performance.svg)

## Automated tests

On an SSE3-compatible x86 system with GCC and Python:
```sh
g++ -O0 -msse3 -std=c++17 tests/test_dot.cpp -o test_dot
./test_dot
python3 -m unittest discover -s tests -v
```
The tests check fractional values, non-multiple-of-four vector lengths and all nine original benchmark combinations. The matrix benchmarks retain their original square, multiple-of-four sizes. Historical performance measurements above are from the original course experiment, not from this revised code.
