#define main benchmark_main
#include "../vector_vector.cpp"
#undef main
#include <cassert>
int main() {
    float a[] = {0.5f, -0.5f, 0.25f, 2.0f, 3.0f, 0.125f, 0.25f};
    float b[] = {0.5f, 2.0f, 4.0f, 0.125f, -2.0f, 0.5f, 0.5f};
    for (int n = 0; n <= 7; ++n) {
        float expected = 0;
        for (int i = 0; i < n; ++i) expected += a[i]*b[i];
        assert(std::fabs(vec(a,b,n)-expected)<1e-6f);
        assert(std::fabs(vec_sse(a,b,n)-expected)<1e-6f);
    }
    return 0;
}
