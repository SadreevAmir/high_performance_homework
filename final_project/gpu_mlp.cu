#include "data.h"
#include "mlp.h"
#include "model_io.h"

#include <cuda_runtime.h>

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
#define CUDA_BLOCK_SIZE 128

static_assert(sizeof(MLPGrad) == MLP_GRAD_FLOAT_COUNT * sizeof(float),
              "MLPGrad must stay a contiguous float buffer");

static void cuda_check(cudaError_t err, const char *what)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err));
        exit(1);
    }
}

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

__global__ static void accumulate_gradient_kernel(const MLP *m,
                                                  MLPGrad *grad,
                                                  const float *x,
                                                  const float *y,
                                                  int n,
                                                  float *loss)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    float xi = x[idx];
    float target = y[idx];
    float a1[H1];
    float a2[H2];
    float grad_a2[H2];
    float grad_z2[H2];
    float grad_a1[H1];
    float grad_z1[H1];
    float pred = m->l3.b[0];

    for (int j = 0; j < H1; j++) {
        a1[j] = tanhf(m->l1.w[0][j] * xi + m->l1.b[j]);
    }

    for (int j = 0; j < H2; j++) {
        float z = m->l2.b[j];

        for (int i = 0; i < H1; i++) {
            z += m->l2.w[i][j] * a1[i];
        }

        a2[j] = tanhf(z);
        pred += m->l3.w[j][0] * a2[j];
    }

    float error = pred - target;

    atomicAdd(loss, 0.5f * error * error);

    for (int j = 0; j < H2; j++) {
        grad_a2[j] = error * m->l3.w[j][0];
        atomicAdd(&grad->w3[j], error * a2[j]);
    }

    atomicAdd(&grad->b3, error);

    for (int j = 0; j < H2; j++) {
        grad_z2[j] = grad_a2[j] * (1.0f - a2[j] * a2[j]);
        atomicAdd(&grad->b2[j], grad_z2[j]);
    }

    for (int i = 0; i < H1; i++) {
        grad_a1[i] = 0.0f;

        for (int j = 0; j < H2; j++) {
            grad_a1[i] += grad_z2[j] * m->l2.w[i][j];
            atomicAdd(&grad->w2[i][j], grad_z2[j] * a1[i]);
        }
    }

    for (int j = 0; j < H1; j++) {
        grad_z1[j] = grad_a1[j] * (1.0f - a1[j] * a1[j]);
        atomicAdd(&grad->w1[j], grad_z1[j] * xi);
        atomicAdd(&grad->b1[j], grad_z1[j]);
    }
}

static float accumulate_gradient_gpu(const MLP *model,
                                     MLP *d_model,
                                     MLPGrad *d_grad,
                                     float *d_loss,
                                     const float *d_x,
                                     const float *d_y,
                                     int start,
                                     int n,
                                     MLPGrad *host_grad)
{
    float host_loss = 0.0f;
    int blocks = (n + CUDA_BLOCK_SIZE - 1) / CUDA_BLOCK_SIZE;

    zero_grad(host_grad);

    if (n <= 0) {
        return 0.0f;
    }

    cuda_check(cudaMemcpy(d_model, model, sizeof(*model), cudaMemcpyHostToDevice),
               "copy model to GPU");
    cuda_check(cudaMemset(d_grad, 0, sizeof(*d_grad)), "clear GPU gradient");
    cuda_check(cudaMemset(d_loss, 0, sizeof(*d_loss)), "clear GPU loss");

    accumulate_gradient_kernel<<<blocks, CUDA_BLOCK_SIZE>>>(
        d_model, d_grad, d_x + start, d_y + start, n, d_loss);
    cuda_check(cudaGetLastError(), "launch accumulate_gradient_kernel");
    cuda_check(cudaDeviceSynchronize(), "synchronize accumulate_gradient_kernel");

    cuda_check(cudaMemcpy(host_grad, d_grad, sizeof(*host_grad), cudaMemcpyDeviceToHost),
               "copy gradient from GPU");
    cuda_check(cudaMemcpy(&host_loss, d_loss, sizeof(host_loss), cudaMemcpyDeviceToHost),
               "copy loss from GPU");

    return host_loss;
}

int main(int argc, char **argv)
{
    int rank = 0;
    int world_size = 1;
    int train_n = 0;
    int device_count = 0;
    float *all_x = NULL;
    float *all_y = NULL;
    float *local_x = NULL;
    float *local_y = NULL;
    float *d_x = NULL;
    float *d_y = NULL;
    float *d_loss = NULL;
    MLP *d_model = NULL;
    MLPGrad *d_grad = NULL;
    int *counts = NULL;
    int *displs = NULL;
    int local_alloc_n = 0;

#ifdef USE_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
#else
    (void)argc;
    (void)argv;
#endif

    cuda_check(cudaGetDeviceCount(&device_count), "get CUDA device count");

    if (device_count <= 0) {
        fprintf(stderr, "No CUDA devices found\n");
        exit(1);
    }

    cuda_check(cudaSetDevice(rank % device_count), "set CUDA device");

    counts = (int *)malloc((size_t)world_size * sizeof(*counts));
    displs = (int *)malloc((size_t)world_size * sizeof(*displs));

    if (counts == NULL || displs == NULL) {
        fprintf(stderr, "Failed to allocate split metadata\n");
        exit(1);
    }

    if (rank == 0) {
        all_x = (float *)malloc((size_t)MAX_TRAIN_N * sizeof(*all_x));
        all_y = (float *)malloc((size_t)MAX_TRAIN_N * sizeof(*all_y));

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
#endif

    local_alloc_n = counts[rank] > 0 ? counts[rank] : 1;
    local_x = (float *)malloc((size_t)local_alloc_n * sizeof(*local_x));
    local_y = (float *)malloc((size_t)local_alloc_n * sizeof(*local_y));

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

    cuda_check(cudaMalloc((void **)&d_x, (size_t)local_alloc_n * sizeof(*d_x)),
               "allocate GPU x");
    cuda_check(cudaMalloc((void **)&d_y, (size_t)local_alloc_n * sizeof(*d_y)),
               "allocate GPU y");
    cuda_check(cudaMalloc((void **)&d_model, sizeof(*d_model)),
               "allocate GPU model");
    cuda_check(cudaMalloc((void **)&d_grad, sizeof(*d_grad)),
               "allocate GPU gradient");
    cuda_check(cudaMalloc((void **)&d_loss, sizeof(*d_loss)),
               "allocate GPU loss");
    cuda_check(cudaMemcpy(d_x, local_x, (size_t)counts[rank] * sizeof(*d_x),
                          cudaMemcpyHostToDevice),
               "copy x to GPU");
    cuda_check(cudaMemcpy(d_y, local_y, (size_t)counts[rank] * sizeof(*d_y),
                          cudaMemcpyHostToDevice),
               "copy y to GPU");

    srand(SEED);

    MLP model;
    init_model(&model);

    FILE *history = NULL;

    if (rank == 0) {
        history = fopen("gpu_history.csv", "w");

        if (history == NULL) {
            fprintf(stderr, "Cannot open gpu_history.csv\n");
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

                local_batch_n = end - start;
                local_loss = accumulate_gradient_gpu(&model, d_model, d_grad,
                                                     d_loss, d_x, d_y, start,
                                                     local_batch_n, &grad);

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
        write_model_bin("gpu_model.bin", &model);
        write_model_config_json_named("gpu_model_config.json", "gpu_model.bin",
                                      train_n, EPOCHS, LR, SEED);

        printf("\nTraining rows: %d\n", train_n);
        printf("Workers: %d\n", world_size);
        printf("CUDA devices visible: %d\n", device_count);
        printf("Files written: gpu_history.csv, gpu_model.bin, gpu_model_config.json\n");
    }

    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_model);
    cudaFree(d_grad);
    cudaFree(d_loss);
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
