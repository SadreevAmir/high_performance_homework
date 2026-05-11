#ifndef DATA_H
#define DATA_H

#include "mlp.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MAX_TRAIN_N 10000

typedef struct {
    float mse;
    float rmse;
    float mae;
    float max_abs_error;
} Metrics;

int load_dataset_csv(const char *path, float x[], float y[], int max_n);
Metrics evaluate_train(MLP *m, float x[], float y[], int n);

#ifdef __cplusplus
}
#endif

#endif
