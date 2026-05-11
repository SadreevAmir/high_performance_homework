CC ?= gcc
MPICC ?= mpicc
MPICXX ?= mpicxx
NVCC ?= nvcc
CFLAGS ?= -Wall -Wextra -O2
NVCCFLAGS ?= -O2
LDLIBS ?= -lm

COMMON_SOURCES = mlp.c data.c model_io.c
COMMON_OBJECTS = mlp.o data.o model_io.o

.PHONY: all clean mpi cuda mpi_cuda

all: single_cpu_mlp data_parallel_mlp

%.o: %.c mlp.h data.h model_io.h
	$(CC) $(CFLAGS) -c $< -o $@

single_cpu_mlp: single_cpu_mlp.c $(COMMON_SOURCES) mlp.h data.h model_io.h
	$(CC) $(CFLAGS) single_cpu_mlp.c $(COMMON_SOURCES) -o $@ $(LDLIBS)

data_parallel_mlp: data_parallel_mlp.c $(COMMON_SOURCES) mlp.h data.h model_io.h
	$(CC) $(CFLAGS) data_parallel_mlp.c $(COMMON_SOURCES) -o $@ $(LDLIBS)

mpi: data_parallel_mlp.c $(COMMON_SOURCES) mlp.h data.h model_io.h
	$(MPICC) $(CFLAGS) -DUSE_MPI data_parallel_mlp.c $(COMMON_SOURCES) -o data_parallel_mlp_mpi $(LDLIBS)

cuda: gpu_mlp

gpu_mlp: gpu_mlp.cu $(COMMON_OBJECTS) mlp.h data.h model_io.h
	$(NVCC) $(NVCCFLAGS) gpu_mlp.cu $(COMMON_OBJECTS) -o $@ $(LDLIBS)

mpi_cuda: gpu_mlp.cu $(COMMON_OBJECTS) mlp.h data.h model_io.h
	$(NVCC) $(NVCCFLAGS) -DUSE_MPI -ccbin $(MPICXX) gpu_mlp.cu $(COMMON_OBJECTS) -o mpi_gpu_mlp $(LDLIBS)

clean:
	rm -f *.o single_cpu_mlp data_parallel_mlp data_parallel_mlp_mpi gpu_mlp mpi_gpu_mlp
