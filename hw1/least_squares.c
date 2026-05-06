#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

double noise() {
    double value = (double)rand()/RAND_MAX;
    return (value - 0.5) * 0.2;
}

int main(){
    int n = 100000;
    int max_iter = 10000;
    double lr = 0.01;
    int max_threads = omp_get_max_threads();
    double baseline_time = 0.0;
    double theor_a = 2.0;
    double theor_b = 5.0;
    double *x = malloc(n*sizeof(double));
    double *y = malloc(n*sizeof(double));

    for (int i = 0; i < n; ++i){
        x[i] = (double)i/n;
        y[i] = theor_a * x[i] + theor_b + noise();
    }

    for (int num_threads = 1; num_threads <= max_threads; ++num_threads){
        double a = 0.0;
        double b = 0.0;
        double grad_a = 0.0;
        double grad_b = 0.0;
        double time;
        omp_set_num_threads(num_threads);

        double start = omp_get_wtime();
        #pragma omp parallel
        {
            for (int iter = 0; iter < max_iter; ++iter){
                #pragma omp single
                {
                    grad_a = 0.0;
                    grad_b = 0.0;
                }
                #pragma omp for reduction(+:grad_a, grad_b)
                for (int i = 0; i < n; ++i) {
                    double pred = a * x[i] + b;
                    double r = y[i] - pred;

                    grad_a += -2.0*x[i]*r;
                    grad_b += -2.0*r;
                }

                #pragma omp single
                {
                    a -= lr * grad_a / n;
                    b -= lr * grad_b / n;
                }
            }
        }
        time = omp_get_wtime() - start;

        printf("Time: %f s a=%f b=%f\n", time, a, b);
    }
    free(x);
    free(y);
    return 0;
}kf
