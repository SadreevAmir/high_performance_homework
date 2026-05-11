#include "data.h"
#include "mlp.h"
#include "model_io.h"

#include <stdio.h>
#include <stdlib.h>

#ifdef USE_MPI
#include <mpi.h>
#endif

#define EPOCHS 30000
#define LR 0.03f
#define BATCH_SIZE 64
#define REPORT_EVERY 500
#define SEED 42u

static void split_rows(int n, int workers, int counts[], int displs[])
{
    int base = n / workers;
    int extra = n % workers;
    int offset = 0;

    for (int i = 0; i < workers; i++) {
        counts[i] = base + (i < extra ? 1 : 0);
        displs[i] = offset;
        offset += counts[i];
    }
}

int main(int argc, char **argv)
{
    int rank = 0;
    int world_size = 1;
    int train_n = 0;
    float *all_x = NULL;
    float *all_y = NULL;
    float *local_x = NULL;
    float *local_y = NULL;
    int *counts = NULL;
    int *displs = NULL;

#ifdef USE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
#else
    (void)argc;
    (void)argv;
#endif

    counts = malloc((size_t)world_size * sizeof(*counts));
    displs = malloc((size_t)world_size * sizeof(*displs));

    if (counts == NULL || displs == NULL) {
        fprintf(stderr, "Failed to allocate split metadata\n");
        exit(1);
    }

    if (rank == 0) {
        all_x = malloc((size_t)MAX_TRAIN_N * sizeof(*all_x));
        all_y = malloc((size_t)MAX_TRAIN_N * sizeof(*all_y));

        if (all_x == NULL || all_y == NULL) {
            fprintf(stderr, "Failed to allocate dataset buffers\n");
            exit(1);
        }

        train_n = load_dataset_csv("train_data.csv", all_x, all_y, MAX_TRAIN_N);
        split_rows(train_n, world_size, counts, displs);
    }

#ifdef USE_MPI
    MPI_Bcast(&train_n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(counts, world_size, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(displs, world_size, MPI_INT, 0, MPI_COMM_WORLD);
#else
    (void)split_rows;
#endif

    local_x = malloc((size_t)counts[rank] * sizeof(*local_x));
    local_y = malloc((size_t)counts[rank] * sizeof(*local_y));

    if (local_x == NULL || local_y == NULL) {
        fprintf(stderr, "rank %d failed to allocate local dataset buffers\n", rank);
        exit(1);
    }

#ifdef USE_MPI
    MPI_Scatterv(all_x, counts, displs, MPI_FLOAT, local_x, counts[rank],
                 MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Scatterv(all_y, counts, displs, MPI_FLOAT, local_y, counts[rank],
                 MPI_FLOAT, 0, MPI_COMM_WORLD);
#else
    for (int i = 0; i < counts[rank]; i++) {
        local_x[i] = all_x[i];
        local_y[i] = all_y[i];
    }
#endif

    srand(SEED);

    MLP model;
    init_model(&model);

    FILE *history = NULL;

    if (rank == 0) {
        history = fopen("data_parallel_history.csv", "w");

        if (history == NULL) {
            fprintf(stderr, "Cannot open data_parallel_history.csv\n");
            exit(1);
        }

        fprintf(history, "epoch,train_loss,train_mse,train_rmse,train_mae,train_max_abs_error\n");
    }

    for (int epoch = 0; epoch <= EPOCHS; epoch++) {
        float train_loss = 0.0f;

        if (epoch > 0) {
            int max_local_n = 0;

            for (int r = 0; r < world_size; r++) {
                if (counts[r] > max_local_n) {
                    max_local_n = counts[r];
                }
            }

            for (int start = 0; start < max_local_n; start += BATCH_SIZE) {
                MLPGrad grad;
                float local_loss = 0.0f;
                float batch_loss = 0.0f;
                int local_batch_n = 0;
                int global_batch_n = 0;
                int end = start + BATCH_SIZE;

                if (end > counts[rank]) {
                    end = counts[rank];
                }

                zero_grad(&grad);

                for (int i = start; i < end; i++) {
                    local_loss += accumulate_gradient(&model, &grad, local_x[i], local_y[i]);
                    local_batch_n++;
                }

#ifdef USE_MPI
                MPI_Allreduce(MPI_IN_PLACE, &grad, MLP_GRAD_FLOAT_COUNT, MPI_FLOAT,
                              MPI_SUM, MPI_COMM_WORLD);
                MPI_Allreduce(&local_loss, &batch_loss, 1, MPI_FLOAT, MPI_SUM,
                              MPI_COMM_WORLD);
                MPI_Allreduce(&local_batch_n, &global_batch_n, 1, MPI_INT,
                              MPI_SUM, MPI_COMM_WORLD);
#else
                batch_loss = local_loss;
                global_batch_n = local_batch_n;
#endif

                if (global_batch_n > 0) {
                    train_loss += batch_loss;
                    apply_gradients(&model, &grad, LR, 1.0f / global_batch_n);
                }
            }

            train_loss /= train_n;
        }

        if (rank == 0 && (epoch % REPORT_EVERY == 0 || epoch == EPOCHS)) {
            Metrics train_metrics = evaluate_train(&model, all_x, all_y, train_n);

            if (epoch == 0) {
                train_loss = 0.5f * train_metrics.mse;
            }

            fprintf(history, "%d,%.9f,%.9f,%.9f,%.9f,%.9f\n",
                    epoch, train_loss,
                    train_metrics.mse, train_metrics.rmse, train_metrics.mae,
                    train_metrics.max_abs_error);

            printf("epoch %5d | loss %.8f | train rmse %.8f | train mae %.8f | max err %.8f\n",
                   epoch, train_loss, train_metrics.rmse, train_metrics.mae,
                   train_metrics.max_abs_error);
        }
    }

    if (rank == 0) {
        fclose(history);
        write_model_bin("data_parallel_model.bin", &model);
        write_model_config_json_named("data_parallel_model_config.json",
                                      "data_parallel_model.bin",
                                      train_n, EPOCHS, LR, SEED);

        printf("\nTraining rows: %d\n", train_n);
        printf("Workers: %d\n", world_size);
        printf("Files written: data_parallel_history.csv, data_parallel_model.bin, data_parallel_model_config.json\n");
    }

    free(local_x);
    free(local_y);
    free(all_x);
    free(all_y);
    free(counts);
    free(displs);

#ifdef USE_MPI
    MPI_Finalize();
#endif

    return 0;
}
