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

void runAddGelu(const float* a, const float* b, float* separate, float* fused,
                int size, int iterations) {
    size_t bytes = size * sizeof(float);
    float *da, *db, *tmp = nullptr, *ds = nullptr, *df = nullptr;
    check(cudaMalloc(&da, bytes));
    check(cudaMalloc(&db, bytes));
    if (separate) {
        check(cudaMalloc(&tmp, bytes));
        check(cudaMalloc(&ds, bytes));
    }
    if (fused) check(cudaMalloc(&df, bytes));
    check(cudaMemcpy(da, a, bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(db, b, bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    std::printf("iteration\tmode\tkernel_ms\n");
    for (int i = -4; i < iterations; ++i) {
        for (int j = 0; j < 2; ++j) {
            bool useFused = (i + j) % 2 != 0;
            if (useFused ? !fused : !separate) continue;

            check(cudaEventRecord(start));
            if (useFused) runFused(da, db, df, size);
            else runSeparate(da, db, tmp, ds, size);
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            if (i >= 0) {
                float ms;
                check(cudaEventElapsedTime(&ms, start, stop));
                std::printf("%d\t%s\t%.6f\n", i + 1, useFused ? "fused" : "separate", ms);
            }
        }
    }
    if (separate) check(cudaMemcpy(separate, ds, bytes, cudaMemcpyDeviceToHost));
    if (fused) check(cudaMemcpy(fused, df, bytes, cudaMemcpyDeviceToHost));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaFree(da));
    check(cudaFree(db));
    check(cudaFree(tmp));
    check(cudaFree(ds));
    check(cudaFree(df));
}
