#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <string>

__global__ void ProfilerWarmupKernel() {}
__global__ void EmptyKernel() {}

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(result));
        std::exit(EXIT_FAILURE);
    }
}

int main(int argc, char** argv) {
    std::string mode = "cold";
    if (argc == 3 && std::string(argv[1]) == "--mode") {
        mode = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "Usage: emptyKernelOverhead [--mode cold|steady]\n");
        return argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") ? 0 : 1;
    }
    if (mode != "cold" && mode != "steady") {
        std::fprintf(stderr, "Mode must be cold or steady\n");
        return 1;
    }

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    if (mode == "steady") {
        ProfilerWarmupKernel<<<1, 1>>>();
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
    }
    check(cudaEventRecord(start));
    EmptyKernel<<<1, 1>>>();
    check(cudaGetLastError());
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    float ms;
    check(cudaEventElapsedTime(&ms, start, stop));
    std::fprintf(stderr, "EmptyKernel mode=%s kernel_ms=%.6f\n", mode.c_str(), ms);
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
}
