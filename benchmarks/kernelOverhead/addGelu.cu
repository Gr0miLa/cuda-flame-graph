#include "cuda/kernels.cuh"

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
