#include "mlp.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(MLPGrad) == MLP_GRAD_FLOAT_COUNT * sizeof(float),
               "MLPGrad must stay a contiguous float buffer");

static float rand_float(float a, float b)
{
    return a + ((float)rand() / RAND_MAX) * (b - a);
}

static void init_linear(LinearLayer *layer, int in_dim, int out_dim,
                        float init_abs)
{
    layer->in_dim = in_dim;
    layer->out_dim = out_dim;

    for (int i = 0; i < MAX_LAYER_DIM; i++) {
        for (int j = 0; j < MAX_LAYER_DIM; j++) {
            layer->w[i][j] = 0.0f;
        }
    }

    for (int j = 0; j < MAX_LAYER_DIM; j++) {
        layer->b[j] = 0.0f;
    }

    for (int i = 0; i < in_dim; i++) {
        for (int j = 0; j < out_dim; j++) {
            layer->w[i][j] = rand_float(-init_abs, init_abs);
        }
    }
}

void init_model(MLP *m)
{
    init_linear(&m->l1, INPUT_DIM, H1, 0.4f);
    init_linear(&m->l2, H1, H2, 0.35f);
    init_linear(&m->l3, H2, OUTPUT_DIM, 0.35f);
}

static void linear_forward(LinearLayer *layer, const float input[],
                           float output[])
{
    for (int j = 0; j < layer->out_dim; j++) {
        float value = layer->b[j];

        for (int i = 0; i < layer->in_dim; i++) {
            value += layer->w[i][j] * input[i];
        }

        output[j] = value;
    }
}

static void tanh_forward(const float input[], float output[], int n)
{
    for (int i = 0; i < n; i++) {
        output[i] = tanhf(input[i]);
    }
}

static void tanh_backward(const float activation[],
                          const float grad_activation[], float grad_z[], int n)
{
    for (int i = 0; i < n; i++) {
        grad_z[i] = grad_activation[i] * (1.0f - activation[i] * activation[i]);
    }
}

static void linear_backward_update(LinearLayer *layer, const float input[],
                                   const float grad_output[],
                                   float grad_input[], float lr)
{
    for (int i = 0; i < layer->in_dim; i++) {
        grad_input[i] = 0.0f;

        for (int j = 0; j < layer->out_dim; j++) {
            grad_input[i] += grad_output[j] * layer->w[i][j];
        }
    }

    for (int i = 0; i < layer->in_dim; i++) {
        for (int j = 0; j < layer->out_dim; j++) {
            layer->w[i][j] -= lr * grad_output[j] * input[i];
        }
    }

    for (int j = 0; j < layer->out_dim; j++) {
        layer->b[j] -= lr * grad_output[j];
    }
}

static float forward(MLP *m, float x, float a1[H1], float a2[H2])
{
    float x_vec[INPUT_DIM] = {x};
    float z1[H1];
    float z2[H2];
    float out[OUTPUT_DIM];

    linear_forward(&m->l1, x_vec, z1);
    tanh_forward(z1, a1, H1);

    linear_forward(&m->l2, a1, z2);
    tanh_forward(z2, a2, H2);

    linear_forward(&m->l3, a2, out);

    return out[0];
}

float predict(MLP *m, float x)
{
    float a1[H1];
    float a2[H2];

    return forward(m, x, a1, a2);
}

float train_one(MLP *m, float x, float y, float lr)
{
    float x_vec[INPUT_DIM] = {x};
    float a1[H1];
    float a2[H2];
    float grad_pred[OUTPUT_DIM];
    float grad_a2[H2];
    float grad_z2[H2];
    float grad_a1[H1];
    float grad_z1[H1];
    float grad_x[INPUT_DIM];

    float pred = forward(m, x, a1, a2);
    float error = pred - y;
    float loss = 0.5f * error * error;

    grad_pred[0] = error;
    linear_backward_update(&m->l3, a2, grad_pred, grad_a2, lr);

    tanh_backward(a2, grad_a2, grad_z2, H2);
    linear_backward_update(&m->l2, a1, grad_z2, grad_a1, lr);

    tanh_backward(a1, grad_a1, grad_z1, H1);
    linear_backward_update(&m->l1, x_vec, grad_z1, grad_x, lr);

    return loss;
}

void zero_grad(MLPGrad *g)
{
    memset(g, 0, sizeof(*g));
}

float accumulate_gradient(MLP *m, MLPGrad *g, float x, float y)
{
    float a1[H1];
    float a2[H2];
    float grad_a2[H2];
    float grad_z2[H2];
    float grad_a1[H1];
    float grad_z1[H1];

    float pred = forward(m, x, a1, a2);
    float error = pred - y;
    float loss = 0.5f * error * error;

    for (int j = 0; j < H2; j++) {
        grad_a2[j] = error * m->l3.w[j][0];
        g->w3[j] += error * a2[j];
    }
    g->b3 += error;

    tanh_backward(a2, grad_a2, grad_z2, H2);

    for (int i = 0; i < H1; i++) {
        grad_a1[i] = 0.0f;

        for (int j = 0; j < H2; j++) {
            grad_a1[i] += grad_z2[j] * m->l2.w[i][j];
            g->w2[i][j] += grad_z2[j] * a1[i];
        }
    }

    for (int j = 0; j < H2; j++) {
        g->b2[j] += grad_z2[j];
    }

    tanh_backward(a1, grad_a1, grad_z1, H1);

    for (int j = 0; j < H1; j++) {
        g->w1[j] += grad_z1[j] * x;
        g->b1[j] += grad_z1[j];
    }

    return loss;
}

void apply_gradients(MLP *m, MLPGrad *g, float lr, float scale)
{
    float step = lr * scale;

    for (int j = 0; j < H1; j++) {
        m->l1.w[0][j] -= step * g->w1[j];
        m->l1.b[j] -= step * g->b1[j];
    }

    for (int i = 0; i < H1; i++) {
        for (int j = 0; j < H2; j++) {
            m->l2.w[i][j] -= step * g->w2[i][j];
        }
    }

    for (int j = 0; j < H2; j++) {
        m->l2.b[j] -= step * g->b2[j];
        m->l3.w[j][0] -= step * g->w3[j];
    }

    m->l3.b[0] -= step * g->b3;
}

float train_batch(MLP *m, float x[], float y[], int n, float lr)
{
    MLPGrad grad;
    float loss = 0.0f;

    zero_grad(&grad);

    for (int i = 0; i < n; i++) {
        loss += accumulate_gradient(m, &grad, x[i], y[i]);
    }

    apply_gradients(m, &grad, lr, 1.0f / n);

    return loss / n;
}
