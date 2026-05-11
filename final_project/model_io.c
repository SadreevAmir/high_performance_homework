#include "model_io.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void write_or_die(const void *ptr, size_t size, size_t count, FILE *f,
                         const char *what)
{
    if (fwrite(ptr, size, count, f) != count) {
        fprintf(stderr, "Failed to write %s\n", what);
        fclose(f);
        exit(1);
    }
}

void write_model_bin(const char *path, MLP *m)
{
    FILE *f = fopen(path, "wb");

    if (f == NULL) {
        fprintf(stderr, "Cannot open %s\n", path);
        exit(1);
    }

    char magic[4] = {'M', 'L', 'P', '1'};
    uint32_t version = 1;
    uint32_t input_dim = INPUT_DIM;
    uint32_t h1 = H1;
    uint32_t h2 = H2;
    uint32_t output_dim = OUTPUT_DIM;

    write_or_die(magic, sizeof(magic[0]), 4, f, "magic");
    write_or_die(&version, sizeof(version), 1, f, "version");
    write_or_die(&input_dim, sizeof(input_dim), 1, f, "input_dim");
    write_or_die(&h1, sizeof(h1), 1, f, "h1");
    write_or_die(&h2, sizeof(h2), 1, f, "h2");
    write_or_die(&output_dim, sizeof(output_dim), 1, f, "output_dim");

    for (int j = 0; j < H1; j++) {
        write_or_die(&m->l1.w[0][j], sizeof(float), 1, f, "w1");
    }
    write_or_die(m->l1.b, sizeof(float), H1, f, "b1");

    for (int i = 0; i < H1; i++) {
        for (int j = 0; j < H2; j++) {
            write_or_die(&m->l2.w[i][j], sizeof(float), 1, f, "w2");
        }
    }
    write_or_die(m->l2.b, sizeof(float), H2, f, "b2");

    for (int j = 0; j < H2; j++) {
        write_or_die(&m->l3.w[j][0], sizeof(float), 1, f, "w3");
    }
    write_or_die(&m->l3.b[0], sizeof(float), 1, f, "b3");

    fclose(f);
}

void write_model_config_json(const char *path, int train_n, int epochs,
                             float learning_rate, unsigned int seed)
{
    write_model_config_json_named(path, "model.bin", train_n, epochs,
                                  learning_rate, seed);
}

void write_model_config_json_named(const char *path, const char *binary_file,
                                   int train_n, int epochs,
                                   float learning_rate, unsigned int seed)
{
    FILE *f = fopen(path, "w");

    if (f == NULL) {
        fprintf(stderr, "Cannot open %s\n", path);
        exit(1);
    }

    fprintf(f, "{\n");
    fprintf(f, "  \"format\": \"mlp_binary_checkpoint\",\n");
    fprintf(f, "  \"version\": 1,\n");
    fprintf(f, "  \"binary_file\": \"%s\",\n", binary_file);
    fprintf(f, "  \"dtype\": \"float32\",\n");
    fprintf(f, "  \"endianness\": \"native_little_endian\",\n");
    fprintf(f, "  \"architecture\": {\n");
    fprintf(f, "    \"input_dim\": %d,\n", INPUT_DIM);
    fprintf(f, "    \"hidden_layers\": [%d, %d],\n", H1, H2);
    fprintf(f, "    \"output_dim\": %d,\n", OUTPUT_DIM);
    fprintf(f, "    \"activation\": \"tanh\"\n");
    fprintf(f, "  },\n");
    fprintf(f, "  \"training\": {\n");
    fprintf(f, "    \"train_rows\": %d,\n", train_n);
    fprintf(f, "    \"epochs\": %d,\n", epochs);
    fprintf(f, "    \"learning_rate\": %.9f,\n", learning_rate);
    fprintf(f, "    \"seed\": %u\n", seed);
    fprintf(f, "  },\n");
    fprintf(f, "  \"tensor_order\": [\n");
    fprintf(f, "    {\"name\": \"w1\", \"shape\": [%d]},\n", H1);
    fprintf(f, "    {\"name\": \"b1\", \"shape\": [%d]},\n", H1);
    fprintf(f, "    {\"name\": \"w2\", \"shape\": [%d, %d], \"layout\": \"row_major\"},\n", H1, H2);
    fprintf(f, "    {\"name\": \"b2\", \"shape\": [%d]},\n", H2);
    fprintf(f, "    {\"name\": \"w3\", \"shape\": [%d]},\n", H2);
    fprintf(f, "    {\"name\": \"b3\", \"shape\": []}\n");
    fprintf(f, "  ],\n");
    fprintf(f, "  \"binary_header\": [\"magic:4s\", \"version:uint32\", \"input_dim:uint32\", \"h1:uint32\", \"h2:uint32\", \"output_dim:uint32\"]\n");
    fprintf(f, "}\n");

    fclose(f);
}
