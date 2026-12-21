#include "kernels.cuh"

void runAddGelu(const float* a, const float* b, float* output, int size, bool fused) {
    size_t bytes = size * sizeof(float);
    float *da, *db, *tmp = nullptr, *result;
    check(cudaMalloc(&da, bytes));
    check(cudaMalloc(&db, bytes));
    check(cudaMalloc(&result, bytes));
    if (!fused) check(cudaMalloc(&tmp, bytes));
    check(cudaMemcpy(da, a, bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(db, b, bytes, cudaMemcpyHostToDevice));

    if (fused) runFused(da, db, result, size);
    else runSeparate(da, db, tmp, result, size);
    check(cudaMemcpy(output, result, bytes, cudaMemcpyDeviceToHost));

    check(cudaFree(da));
    check(cudaFree(db));
    check(cudaFree(tmp));
    check(cudaFree(result));
}
