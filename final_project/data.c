#include "data.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int load_dataset_csv(const char *path, float x[], float y[], int max_n)
{
    char line[256];
    int n = 0;
    FILE *f = fopen(path, "r");

    if (f == NULL) {
        fprintf(stderr, "Cannot open %s\n", path);
        exit(1);
    }

    if (fgets(line, sizeof(line), f) == NULL) {
        fprintf(stderr, "%s is empty\n", path);
        fclose(f);
        exit(1);
    }

    while (fgets(line, sizeof(line), f) != NULL) {
        float xi;
        float yi;

        if (n >= max_n) {
            fprintf(stderr, "Too many rows in %s; max is %d\n", path, max_n);
            fclose(f);
            exit(1);
        }

        if (sscanf(line, " %f , %f", &xi, &yi) == 2) {
            x[n] = xi;
            y[n] = yi;
            n++;
        }
    }

    fclose(f);

    if (n == 0) {
        fprintf(stderr, "No data rows parsed from %s\n", path);
        exit(1);
    }

    return n;
}

Metrics evaluate_train(MLP *m, float x[], float y[], int n)
{
    Metrics metrics = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int i = 0; i < n; i++) {
        float pred = predict(m, x[i]);
        float error = pred - y[i];
        float abs_error = fabsf(error);

        metrics.mse += error * error;
        metrics.mae += abs_error;

        if (abs_error > metrics.max_abs_error) {
            metrics.max_abs_error = abs_error;
        }
    }

    metrics.mse /= n;
    metrics.rmse = sqrtf(metrics.mse);
    metrics.mae /= n;

    return metrics;
}
