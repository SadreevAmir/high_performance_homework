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

int main(int argc, char **argv){
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int N_messages = atoi(argv[1]);

    for (int message_len = 1; message_len <= 262144; message_len *= 2){
        MPI_Barrier(MPI_COMM_WORLD);
        double t_start = MPI_Wtime();

        if (rank == 0){
            int message[message_len];
            int reciever;
            message[0] = 0;
            reciever = find_reciever(rank, size);
            MPI_Ssend(message, message_len, MPI_INT, reciever, 0, MPI_COMM_WORLD);
        }

        while (1){
            MPI_Status status;
            int len;
            int message[message_len];
            MPI_Recv(message, message_len, MPI_INT, MPI_ANY_SOURCE, 0, MPI_COMM_WORLD, &status);
            if (message[0] == -1){
                break;
            }
            MPI_Get_count(&status, MPI_INT, &len);
            message[0] += 1;
            if (message[0] == 1000000){
                message[0] = -1;
                for (int reciever = 0; reciever < size; ++reciever){
                    if (reciever != rank){
                        MPI_Ssend(message, 1, MPI_INT, reciever, 0, MPI_COMM_WORLD);
                    }
                }
                break;
            }
            int reciever;
            reciever = find_reciever(rank, size);
            MPI_Ssend(message, message_len, MPI_INT, reciever, 0, MPI_COMM_WORLD);
        }

        MPI_Barrier(MPI_COMM_WORLD);
        double t_end = MPI_Wtime();
        double local_time = t_end - t_start;
        double total_time;
        MPI_Reduce(&local_time, &total_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            printf("message_len = %d ints (%d bytes), time = %f sec\n",
                   message_len, (int)(message_len * sizeof(int)), total_time);
        }
    }


    MPI_Finalize();
    return 0;
}
