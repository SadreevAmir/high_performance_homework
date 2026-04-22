#include <stdio.h>
#include <omp.h>

int main(void)
{
    const size_t N = 10000000;
    double step;
    int max_threads = omp_get_max_threads();

    step = 1. / (double)N;

    for (int num_threads = 1; num_threads < max_threads + 1; ++num_threads)
    {
        double pi, sum = 0.;
        double start, end;

        omp_set_num_threads(num_threads);
        start = omp_get_wtime();

        #pragma omp parallel for reduction(+: sum)
        for (int i = 0; i < N; ++i)
        {
            double x = (i + 0.5) * step;
            sum += 4.0 / (1. + x * x);
        }

        end = omp_get_wtime();
        printf("Time: %f s\n", end - start);

        pi = step * sum;

        printf("pi = %.16f\n", pi);
    }
    return 0;
}
