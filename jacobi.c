#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main(){
    int n = 5000;
    int max_iter = 10;
    int max_threads = omp_get_max_threads();

    double *a = calloc(n * n, sizeof(double));

    for (int i = 0; i < n; i++){
        for (int j = 0; j < n; j++){
            if (i == j)
                a[i * n + j] = 4.0;
            else if (abs(i - j) == 1)
                a[i * n + j] = 1.0;
            else
                a[i * n + j] = 0.0;
        }
    }
    double *b = calloc(n, sizeof(double));
    double *x_old = calloc(n, sizeof(double));
    double *x_new = calloc(n, sizeof(double));

    for (int i = 0; i < n; ++i){
        b[i] = 1.0;
    }

    for (int i = 0; i < n; ++i){
        x_old[i] = 0.0;
    }

    for (int i = 0; i < n; ++i){
        x_new[i] = 0.0;
    }

    for (int num_threads = 1; num_threads < max_threads + 1; ++num_threads){
        double start, end;

        for (int i = 0; i < n; ++i){
            x_old[i] = 0.0;
            x_new[i] = 0.0;
        }

        omp_set_num_threads(num_threads);
        start = omp_get_wtime();

        #pragma omp parallel
        {
            for (int iter = 0; iter < max_iter; ++iter){
                #pragma omp for
                for (int i = 0; i < n; ++i) {
                    double sum = 0.0;
                    for (int j = 0; j < n; ++j) {
                        if (j != i) {
                            sum += a[i * n + j] * x_old[j];
                        }
                    }
                    x_new[i] = (b[i] - sum) / a[i * n + i];
                }
                #pragma omp single
                {
                    double *tmp = x_old;
                    x_old = x_new;
                    x_new = tmp;
                }
                #pragma omp barrier
            }
        }

        end = omp_get_wtime();
        printf("Time: %f s\n", end - start);

        for (int i = 0; i < n; ++i){
            printf("x[%d] = %f\n", i, x_old[i]);
        }
    }
    free(a);
    free(b);
    free(x_old);
    free(x_new);
    return 0;
}
