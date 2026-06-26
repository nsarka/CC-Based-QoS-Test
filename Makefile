# overlap_priority_test — Scenario D (multi-comm trafficClass / tx_priority)

CUDA_HOME ?= /usr/local/cuda
NCCL_HOME ?= /mnt/scratch/nsarkauskas/nccl/build
MPI_HOME  ?= /usr/local/mpi

NVCC      ?= $(CUDA_HOME)/bin/nvcc
BUILDDIR  ?= build

CUDA_LIB  ?= $(CUDA_HOME)/lib64
INCLUDES  := -I$(NCCL_HOME)/include -I$(MPI_HOME)/include
LDFLAGS   := -L$(NCCL_HOME)/lib -L$(MPI_HOME)/lib -L$(MPI_HOME)/lib64 -L$(CUDA_LIB)
LIBS      := -lnccl -lmpi -lcudart

NVCC_FLAGS := -O2 -std=c++17 $(INCLUDES)
NVCC_FLAGS += $(NVCC_GENCODE)

.PHONY: all clean

all: $(BUILDDIR)/overlap_priority_test

$(BUILDDIR)/overlap_priority_test: overlap_priority_test.cu | $(BUILDDIR)
	$(NVCC) $(NVCC_FLAGS) -o $@ $< $(LDFLAGS) $(LIBS) -Xlinker "-rpath,$(NCCL_HOME)/lib" -Xlinker "-rpath,$(CUDA_LIB)"

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

clean:
	rm -rf $(BUILDDIR)
