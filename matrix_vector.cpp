#include <immintrin.h>
#include <stdio.h>
#include <time.h>
#include <cstdlib>
#include <cmath>

#define DATA float

const int SIZE = 512;

alignas(16) DATA A[SIZE][SIZE];
alignas(16) DATA B[SIZE];
alignas(16) DATA C_scalar[SIZE];
alignas(16) DATA C_simd[SIZE];

double seconds()
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec + now.tv_nsec / 1000000000.0;
}

void initialize(int n)
{
    for (int i = 0; i < n; i++)
    {
        B[i] = rand() % 2;

        for (int j = 0; j < n; j++)
            A[i][j] = rand() % 2;
    }
}

// Scalar Matrix-Vector Multiplication
void matvec(int n)
{
    for (int i = 0; i < n; i++)
    {
        DATA sum = 0;

        for (int j = 0; j < n; j++)
        {
            sum += A[i][j] * B[j];
        }

        C_scalar[i] = sum;
    }
}

// SIMD Matrix-Vector Multiplication
void matvec_sse(int n)
{
    for (int i = 0; i < n; i++)
    {
        __m128 Z = _mm_setzero_ps();

        for (int j = 0; j < n; j += 4)
        {
            __m128 X = _mm_load_ps(&A[i][j]);
            __m128 Y = _mm_load_ps(&B[j]);

            X = _mm_mul_ps(X, Y);
            Z = _mm_add_ps(Z, X);
        }

        alignas(16) DATA temp[4];
        _mm_store_ps(temp, Z);

        C_simd[i] = temp[0] + temp[1]
                  + temp[2] + temp[3];
    }
}

bool verify(int n)
{
    for (int i = 0; i < n; i++)
    {
        if (fabs(C_scalar[i] - C_simd[i]) > 0.00001f)
            return false;
    }

    return true;
}

int main()
{
    int sizes[] = {128, 256, 512};
    const int repetitions = 1000;

    srand(1);

    for (int n : sizes)
    {
        initialize(n);

        double before, after;
        double scalarTime, simdTime;

        // Measure Scalar
        before = seconds();

        for (int r = 0; r < repetitions; r++)
            matvec(n);

        after = seconds();
        scalarTime = (after - before) / repetitions;

        // Measure SIMD
        before = seconds();

        for (int r = 0; r < repetitions; r++)
            matvec_sse(n);

        after = seconds();
        simdTime = (after - before) / repetitions;

        printf("\nInput Size: %d x %d\n", n, n);
        printf("Scalar Time: %.12f sec\n", scalarTime);
        printf("SIMD Time: %.12f sec\n", simdTime);
        printf("Speedup: %.4fx\n", scalarTime / simdTime);

        printf("Scalar Result[0]: %.6f\n", C_scalar[0]);
        printf("SIMD Result[0]: %.6f\n", C_simd[0]);

        printf("Correctness: %s\n",
               verify(n) ? "PASSED" : "FAILED");
    }

    return 0;
}
