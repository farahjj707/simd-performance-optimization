

#include <immintrin.h>  // portable to all x86 compilers
#include <stdio.h>
#include <time.h>

#define DATA float

const int SIZE = 512;
DATA __attribute__((aligned(16))) A[SIZE] ;
DATA __attribute__((aligned(16))) B[SIZE] ;


double seconds()
{

  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return now.tv_sec + now.tv_nsec / 1000000000.0;
}

void initialize_array(DATA a[], int size)
{
	for (int i = 0 ;  i < size ; i++)
	{
		a[i] = rand()%2;
	}
}

int vec(DATA *s1, DATA *s2,int size) 
{
    int i;
    DATA prod = 0;
 
    for(i=0; i<size; i++) {
        prod += s1[i] * s2[i];
    }
    return prod;
}

int vec_sse(DATA *m1, DATA *m2,int size) 
{

    DATA prod = 0;
    int i;

    __m128 X, Y, Z;

    Z[0] = Z[1] = Z[2] = Z[3] = 0;

    for(i=0; i<size; i+=4) 
    {
        X = _mm_load_ps(&m1[i]);
        Y = _mm_load_ps(&m2[i]);
        X = _mm_mul_ps(X, Y);
        Z = _mm_add_ps(X, Z);
    }

    for(i=0; i<4; i++) 
    {
        prod += Z[i];
    }

    return prod;

}


int main()
{
    int sizes[] = {128, 256, 512};
    const int repetitions = 100000;

    for (int n : sizes)
    {
        initialize_array(A, n);
        initialize_array(B, n);

        DATA r1 = 0, r2 = 0;
        double before, after;
        double scalarTime, simdTime;

        before = seconds();

        for (int i = 0; i < repetitions; i++)
            r1 = vec(A, B, n);

        after = seconds();
        scalarTime = (after - before) / repetitions;

        before = seconds();

        for (int i = 0; i < repetitions; i++)
            r2 = vec_sse(A, B, n);

        after = seconds();
        simdTime = (after - before) / repetitions;

        printf("\nInput Size: %d\n", n);
        printf("Scalar Result: %.6f\n", r1);
        printf("SIMD Result: %.6f\n", r2);
        printf("Scalar Time: %.12f sec\n", scalarTime);
        printf("SIMD Time: %.12f sec\n", simdTime);
        printf("Speedup: %.4fx\n", scalarTime / simdTime);

        if (r1 == r2)
            printf("Correctness: PASSED\n");
        else
            printf("Correctness: FAILED\n");
    }

    return 0;
}
