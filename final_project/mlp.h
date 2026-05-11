#ifndef MLP_H
#define MLP_H

#ifdef __cplusplus
extern "C" {
#endif

#define H1 32
#define H2 16
#define INPUT_DIM 1
#define OUTPUT_DIM 1
#define MAX_LAYER_DIM H1

typedef struct {
    int in_dim;
    int out_dim;
    float w[MAX_LAYER_DIM][MAX_LAYER_DIM];
    float b[MAX_LAYER_DIM];
} LinearLayer;

typedef struct {
    LinearLayer l1;
    LinearLayer l2;
    LinearLayer l3;
} MLP;

#define MLP_GRAD_FLOAT_COUNT (H1 + H1 + H1 * H2 + H2 + H2 + 1)

typedef struct {
    float w1[H1];
    float b1[H1];
    float w2[H1][H2];
    float b2[H2];
    float w3[H2];
    float b3;
} MLPGrad;

void init_model(MLP *m);
float predict(MLP *m, float x);
float train_one(MLP *m, float x, float y, float lr);
void zero_grad(MLPGrad *g);
float accumulate_gradient(MLP *m, MLPGrad *g, float x, float y);
void apply_gradients(MLP *m, MLPGrad *g, float lr, float scale);
float train_batch(MLP *m, float x[], float y[], int n, float lr);

#ifdef __cplusplus
}
#endif

#endif
