#include <stdbool.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

bool rule[8];
void print_cells(bool *cells, int n){
    for (int i = 0; i < n; i++) printf("%d", cells[i]);
    printf("\n");
    }

void make_step(bool *old, bool *new, int len){
    for (int i = 1; i < len - 1; i++)
        new[i] = rule[4*old[i-1] + 2*old[i] + old[i+1]];
    new[0] = old[0];
    new[len-1] = old[len-1];
}

void initial_state(bool* cells){
    cells[10] = true;
}

int main(int argc, char **argv){
    long int N = 120000000;
    int steps = 10;
    for (int i = 0; i < 8; i++)
        rule[i] = atoi(argv[i + 1]);

    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int chunk = N/size + 2;
    int left, right;
    if (rank == 0){
        left = MPI_PROC_NULL;
    }
    else{
        left = rank - 1;
    }
    if (rank == size - 1){
        right = MPI_PROC_NULL;
    } 
    else{
        right = rank + 1;
    }

    bool *cells;
    if (rank == 0){
        cells = calloc(N, sizeof(bool));
        initial_state(cells);
    }
    bool *old = calloc(chunk, sizeof(bool));
    bool *new = malloc(chunk * sizeof(bool));

    MPI_Scatter(cells, chunk - 2, MPI_C_BOOL, old + 1, chunk - 2, MPI_C_BOOL, 0, MPI_COMM_WORLD);

    double t_start = MPI_Wtime();
    for (int step = 0; step < steps; step++){
        MPI_Sendrecv(old + 1, 1, MPI_C_BOOL, left,  0,
                     old, 1, MPI_C_BOOL, left,  0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(old + chunk - 2, 1, MPI_C_BOOL, right, 0,
                     old + chunk - 1, 1, MPI_C_BOOL, right, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        make_step(old, new, chunk);
        bool *tmp = old; 
        old = new; 
        new = tmp;
    }

    MPI_Gather(old + 1, chunk - 2, MPI_C_BOOL, cells, chunk - 2, MPI_C_BOOL, 0, MPI_COMM_WORLD);




    if (rank == 0){
        printf("workers=%d  time=%.6fs\n", size, MPI_Wtime() - t_start);
    }

    if (rank == 0){
    free(cells);
    }
    free(old);
    free(new);
    MPI_Finalize();
    return 0;
}
