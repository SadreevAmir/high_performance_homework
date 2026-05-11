#ifndef MODEL_IO_H
#define MODEL_IO_H

#include "mlp.h"

#ifdef __cplusplus
extern "C" {
#endif

void write_model_bin(const char *path, MLP *m);
void write_model_config_json(const char *path, int train_n, int epochs,
                             float learning_rate, unsigned int seed);
void write_model_config_json_named(const char *path, const char *binary_file,
                                   int train_n, int epochs,
                                   float learning_rate, unsigned int seed);

#ifdef __cplusplus
}
#endif

#endif
