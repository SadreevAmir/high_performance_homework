#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

int main ()
{
    const size_t N = 100;
    const size_t chunk = 3;

    int i, tid;
    float a[N], b[N], c[N];

    double start, end;
    start = omp_get_wtime();

    #pragma omp parallel for
    for (int i = 0; i < N; ++i)
    {
        a[i] = b[i] = (float)i;
    }

    end = omp_get_wtime();
    printf("%f\n", end - start);

    start = omp_get_wtime();

    #pragma omp parallel for \
    shared(a,b,c,chunk) \
    private(tid) \
    schedule(static,chunk)
    for (i = 0; i < N; ++i)
    {
        tid = omp_get_thread_num();
        c[i] = a[i] + b[i];
        printf("tid = %d, c[%d] = %f\n", tid, i, c[i]);
    }

    end = omp_get_wtime();
    printf("%f\n", end - start);

    return 0;
}
