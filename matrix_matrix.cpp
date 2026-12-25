
#include <immintrin.h>
#include <stdio.h>
#include <time.h>
#include <cstdlib>
#include <cmath>

#define DATA float

const int SIZE = 512;

alignas(16) DATA A[SIZE][SIZE];
alignas(16) DATA B[SIZE][SIZE];
alignas(16) DATA C_scalar[SIZE][SIZE];
alignas(16) DATA C_simd[SIZE][SIZE];

double seconds()
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec + now.tv_nsec / 1000000000.0;
}

// Initialize input matrices
void initialize(int n)
{
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            A[i][j] = rand() % 2;
            B[i][j] = rand() % 2;
        }
    }
}

// Scalar Matrix-Matrix Multiplication
void matmul(int n)
{
    // Reset result matrix
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            C_scalar[i][j] = 0;

    for (int i = 0; i < n; i++)
    {
        for (int k = 0; k < n; k++)
        {
            for (int j = 0; j < n; j++)
            {
                C_scalar[i][j] +=
                    A[i][k] * B[k][j];
            }
        }
    }
}

// SIMD Matrix-Matrix Multiplication
void matmul_sse(int n)
{
    // Reset result matrix
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            C_simd[i][j] = 0;

    for (int i = 0; i < n; i++)
    {
        for (int k = 0; k < n; k++)
        {
            __m128 X = _mm_set1_ps(A[i][k]);

            for (int j = 0; j < n; j += 4)
            {
                __m128 Y = _mm_load_ps(&B[k][j]);

                __m128 Z = _mm_load_ps(&C_simd[i][j]);

                __m128 product = _mm_mul_ps(X, Y);

                Z = _mm_add_ps(Z, product);

                _mm_store_ps(&C_simd[i][j], Z);
            }
        }
    }
}

// Verify all result elements
bool verify(int n)
{
    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            if (fabs(C_scalar[i][j] -
                     C_simd[i][j]) > 0.00001f)
            {
                return false;
            }
        }
    }

    return true;
}

int main()
{
    int sizes[] = {128, 256, 512};

    const int repetitions = 10;

    srand(1);

    for (int n : sizes)
    {
        initialize(n);

        double before, after;
        double scalarTime, simdTime;

        // Measure Scalar
        before = seconds();

        for (int r = 0; r < repetitions; r++)
            matmul(n);

        after = seconds();

        scalarTime =
            (after - before) / repetitions;

        // Measure SIMD
        before = seconds();

        for (int r = 0; r < repetitions; r++)
            matmul_sse(n);

        after = seconds();

        simdTime =
            (after - before) / repetitions;

        printf("\nInput Size: %d x %d\n", n, n);

        printf("Scalar Time: %.12f sec\n",
               scalarTime);

        printf("SIMD Time: %.12f sec\n",
               simdTime);

        printf("Speedup: %.4fx\n",
               scalarTime / simdTime);

        printf("Scalar Result[0][0]: %.6f\n",
               C_scalar[0][0]);

        printf("SIMD Result[0][0]: %.6f\n",
               C_simd[0][0]);

        printf("Correctness: %s\n",
               verify(n) ? "PASSED" : "FAILED");
    }

    return 0;
}
