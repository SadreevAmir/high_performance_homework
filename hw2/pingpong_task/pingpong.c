#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int find_reciever(int rank, int size){
    int reciever;
    if (size == 1){
        reciever = 0;
    }
    else{
        reciever = rand() % (size - 1);
        if (reciever >= rank){
            return reciever + 1;
        }
    }
    return reciever;
}

void print_message(int *message, int len){
    for (int i = 0; i < len; i++) {
        printf("%d ", message[i]);
    }
    printf("\n");
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int N_messages = atoi(argv[1]);
    if (rank == 0){
        int message[N_messages + 1];
        int reciever;
        message[0] = 0;
        reciever = find_reciever(rank, size);
        MPI_Ssend(message, 1, MPI_INT, reciever, 0, MPI_COMM_WORLD);
    }
    while (1)
    {
        MPI_Status status;
        int len;
        int message[N_messages+1];
        MPI_Recv(message, N_messages + 1, MPI_INT, MPI_ANY_SOURCE, 0, MPI_COMM_WORLD, &status);
        if (message[0] == -1){
            break;
        }
        MPI_Get_count(&status, MPI_INT, &len);
        message[len] = rank;
        len += 1;
        print_message(message, len);
        if (len == N_messages + 1){
            message[0] = -1;
            for (int reciever = 0; reciever < size; ++reciever) {
                if (reciever != rank) {
                    MPI_Ssend(message, 1, MPI_INT, reciever, 0, MPI_COMM_WORLD);
                }
            }
            break;
        }
        int reciever;
        reciever = find_reciever(rank, size);
        MPI_Ssend(message, len, MPI_INT, reciever, 0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 0;
}
