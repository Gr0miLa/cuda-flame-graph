#pragma once

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>

extern __global__ void vectorAddKernel(const float*, const float*, float*, int);
extern __global__ void GELUKernel(const float*, float*, int);

constexpr int threads = 256;

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

__global__ void addGeluKernel(const float* a, const float* b, float* output, int size) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < size) {
        float x = a[i] + b[i] + 0.0f;
        float x3 = x * x * x;
        float inner = 0.7978845608f * (x + 0.044715f * x3);
        output[i] = 0.5f * x * (1.0f + tanhf(inner));
    }
}

__attribute__((noinline))
void runSeparate(const float* a, const float* b, float* tmp, float* output, int size) {
    int blocks = 1 + (size - 1) / threads;
    vectorAddKernel<<<blocks, threads>>>(a, b, tmp, size);
    check(cudaGetLastError());
    GELUKernel<<<blocks, threads>>>(tmp, output, size);
    check(cudaGetLastError());
}

__attribute__((noinline))
void runFused(const float* a, const float* b, float* output, int size) {
    int blocks = 1 + (size - 1) / threads;
    addGeluKernel<<<blocks, threads>>>(a, b, output, size);
    check(cudaGetLastError());
}
