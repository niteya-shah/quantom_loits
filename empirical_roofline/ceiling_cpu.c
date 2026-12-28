#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const size_t n = 1UL << 26;
    double *a = aligned_alloc(64, n * sizeof(double));
    double *b = aligned_alloc(64, n * sizeof(double));
    if (!a || !b) return 1;
    #pragma omp parallel for
    for (size_t i = 0; i < n; ++i) a[i] = 1.0, b[i] = 2.0;
    double best = 0;
    for (int r = 0; r < 5; ++r) {
        double t = omp_get_wtime();
        #pragma omp parallel
        {
            #pragma omp for
            for (size_t i = 0; i < n; i += 4)
                _mm256_stream_pd(b+i, _mm256_load_pd(a+i));
            _mm_sfence();
        }
        double rate = 16.0*n/(omp_get_wtime()-t)/1e9;
        if (rate > best) best = rate;
    }
    printf("bandwidth_gb_s,%.9g\n", best);
    const int groups = 32768, loops = 16384;
    best = 0;
    double check = 0;
    for (int r = 0; r < 3; ++r) {
        double t = omp_get_wtime(), sum = 0;
        #pragma omp parallel for reduction(+:sum)
        for (int i = 0; i < groups; ++i) {
            __m256d v[8], factor = _mm256_set1_pd(0.9999), inc = _mm256_set1_pd(0.001);
            for (int j = 0; j < 8; ++j) v[j] = _mm256_set1_pd(1.0 + i*1e-6+j);
            for (int k = 0; k < loops; ++k) {
                #pragma GCC unroll 8
                for (int j=0; j<8; ++j) v[j] = _mm256_fmadd_pd(v[j], factor, inc);
            }
            for (int j=0; j<8; ++j) {
                double x[4];
                _mm256_storeu_pd(x,v[j]);
                sum += x[0]+x[1]+x[2]+x[3];
            }
        }
        double rate = (double)groups*loops*8*4*2/(omp_get_wtime()-t)/1e9;
        if (rate > best) best = rate;
        check += sum;
    }
    printf("compute_gflops,%.9g\n", best);
    fprintf(stderr, "checksum %.9g %.9g\n", check, b[n-1]);
    free(a); free(b);
    return 0;
}
