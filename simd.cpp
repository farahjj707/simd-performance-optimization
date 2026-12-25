#include <immintrin.h>  // portable to all x86 compilers
#include <stdio.h>
#include <time.h>
#include <cstdlib>
#include <cmath>

#define DATA float

const int SIZE = 1024*1024;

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

DATA vec(DATA *s1, DATA *s2,int size) 
{
    int i;
    DATA prod = 0;
 
    for(i=0; i<size; i++) {
        prod += s1[i] * s2[i];
    }
    return prod;
}

DATA vec_sse(DATA *m1, DATA *m2,int size) 
{

    __m128 sum = _mm_setzero_ps();
    int i = 0;
    for (; i + 4 <= size; i += 4) {
        sum = _mm_add_ps(sum, _mm_mul_ps(_mm_loadu_ps(&m1[i]), _mm_loadu_ps(&m2[i])));
    }
    alignas(16) DATA lanes[4];
    _mm_store_ps(lanes, sum);
    DATA prod = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; i < size; ++i) prod += m1[i] * m2[i];
    return prod;
}

int main()
{


	DATA r;
	double before,after;

	initialize_array(A,SIZE);
	initialize_array(B,SIZE);

	before = seconds();

	r = vec(A,B,SIZE);

	after = seconds();

	printf("Result:%f Time:%f\n",r,after-before);


	before = seconds();

	r = vec_sse(A,B,SIZE);

	after = seconds();

	printf("Result:%f Time:%f\n",r,after-before);

    return 0;
}
