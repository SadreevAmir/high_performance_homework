#include "data.h"
#include "mlp.h"
#include "model_io.h"

#include <stdio.h>
#include <stdlib.h>

#define EPOCHS 30000
#define LR 0.003f
#define REPORT_EVERY 500
#define SEED 42u

int main(void)
{
    srand(SEED);

    float train_x[MAX_TRAIN_N];
    float train_y[MAX_TRAIN_N];
    int train_n = load_dataset_csv("train_data.csv", train_x, train_y, MAX_TRAIN_N);

    MLP model;
    init_model(&model);

    FILE *history = fopen("training_history.csv", "w");

    if (history == NULL) {
        fprintf(stderr, "Cannot open training_history.csv\n");
        return 1;
    }

    fprintf(history, "epoch,train_loss,train_mse,train_rmse,train_mae,train_max_abs_error\n");

    for (int epoch = 0; epoch <= EPOCHS; epoch++) {
        float train_loss = 0.0f;

        if (epoch > 0) {
            for (int i = 0; i < train_n; i++) {
                train_loss += train_one(&model, train_x[i], train_y[i], LR);
            }
            train_loss /= train_n;
        }

        if (epoch % REPORT_EVERY == 0 || epoch == EPOCHS) {
            Metrics train_metrics = evaluate_train(&model, train_x, train_y, train_n);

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

    fclose(history);
    write_model_bin("model.bin", &model);
    write_model_config_json("model_config.json", train_n, EPOCHS, LR, SEED);

    printf("\nTraining rows: %d\n", train_n);
    printf("Files written: training_history.csv, model.bin, model_config.json\n");

    return 0;
}
