# Makefile - GPU-Accelerated Batch Image Processing (CUDA + NPP)
#
#   make            build bin/batch_image_processor
#   make run        build, generate sample data and run the batch (same as ./run.sh)
#   make clean      remove build output
#
# Override the GPU architecture if needed, e.g. `make ARCH=-arch=sm_75` (T4).

CUDA_PATH ?= /usr/local/cuda
NVCC      ?= $(CUDA_PATH)/bin/nvcc
ARCH      ?=
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo $(ARCH)
INCLUDES  := -Iinclude -I$(CUDA_PATH)/include
LDFLAGS   := -L$(CUDA_PATH)/lib64
LIBS      := -lnppicc -lnppif -lnppc -lcudart

TARGET  := bin/batch_image_processor
SOURCES := src/main.cu src/gpu_pipeline.cu src/cpu_reference.cpp src/image_io.cpp
OBJECTS := $(patsubst src/%,build/%.o,$(SOURCES))

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(OBJECTS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $^ -o $@ $(LDFLAGS) $(LIBS)

build/%.cu.o: src/%.cu $(wildcard include/*.h)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -c $< -o $@

build/%.cpp.o: src/%.cpp $(wildcard include/*.h)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -c $< -o $@

run: $(TARGET)
	./run.sh

clean:
	rm -rf build bin
