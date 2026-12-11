#include <cuda_runtime.h>

#include <cmath>
#include <climits>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

__global__ void ProfilerWarmupKernel() {}

__global__ void VectorAddKernel(const float* a, const float* b, float* c,
                                int size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < size) {
        c[index] = a[index] + b[index];
    }
}

void checkCuda(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        std::cerr << operation << ": " << cudaGetErrorString(result) << '\n';
        std::exit(EXIT_FAILURE);
    }
}

int parsePositive(const char* text, const char* option) {
    char* end = nullptr;
    long value = std::strtol(text, &end, 10);

    if (end == text || *end != '\0' || value <= 0 || value > INT_MAX) {
        std::cerr << "Invalid value for " << option << ": " << text << '\n';
        std::exit(EXIT_FAILURE);
    }

    return static_cast<int>(value);
}

int main(int argc, char** argv) {
    int size = 128 * 1024 * 1024;
    bool steady_mode = false;

    for (int i = 1; i < argc; ++i) {
        std::string argument = argv[i];

        if (argument == "--size" && i + 1 < argc) {
            size = parsePositive(argv[++i], "--size");
        } else if (argument == "--mode" && i + 1 < argc) {
            std::string mode = argv[++i];
            if (mode == "steady") steady_mode = true;
            else if (mode != "cold") {
                std::cerr << "Mode must be cold or steady\n";
                return EXIT_FAILURE;
            }
        } else if (argument == "-h" || argument == "--help") {
            std::cout << "Usage: vectorAddOverhead [--size N] "
                      << "[--mode cold|steady]\n";
            return EXIT_SUCCESS;
        } else {
            std::cerr << "Unknown or incomplete option: " << argument << '\n';
            return EXIT_FAILURE;
        }
    }

    size_t bytes = static_cast<size_t>(size) * sizeof(float);

    std::vector<float> a(size, 1.5f);
    std::vector<float> b(size, 2.5f);
    std::vector<float> c(size);

    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    checkCuda(cudaMalloc(&d_a, bytes), "cudaMalloc d_a");
    checkCuda(cudaMalloc(&d_b, bytes), "cudaMalloc d_b");
    checkCuda(cudaMalloc(&d_c, bytes), "cudaMalloc d_c");
    checkCuda(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice),
              "copy a to GPU");
    checkCuda(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice),
              "copy b to GPU");

    int threads = 256;
    int blocks = (size + threads - 1) / threads;

    if (steady_mode) {
        ProfilerWarmupKernel<<<1, 1>>>();
        checkCuda(cudaGetLastError(), "profiler warm-up kernel launch");
        checkCuda(cudaDeviceSynchronize(), "profiler warm-up synchronization");
    }

    cudaEvent_t start;
    cudaEvent_t stop;
    checkCuda(cudaEventCreate(&start), "create start event");
    checkCuda(cudaEventCreate(&stop), "create stop event");
    checkCuda(cudaEventRecord(start), "record start event");

    VectorAddKernel<<<blocks, threads>>>(d_a, d_b, d_c, size);

    checkCuda(cudaEventRecord(stop), "record stop event");
    checkCuda(cudaEventSynchronize(stop), "wait for stop event");

    float kernel_ms = 0.0f;
    checkCuda(cudaEventElapsedTime(&kernel_ms, start, stop), "measure time");
    std::cerr << "VectorAddKernel size=" << size
              << " mode=" << (steady_mode ? "steady" : "cold")
              << " kernel_ms=" << kernel_ms << '\n';

    checkCuda(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost),
              "copy result to CPU");
    bool correct = std::abs(c[0] - 4.0f) < 0.0001f &&
                   std::abs(c[size - 1] - 4.0f) < 0.0001f;

    checkCuda(cudaEventDestroy(start), "destroy start event");
    checkCuda(cudaEventDestroy(stop), "destroy stop event");
    checkCuda(cudaFree(d_a), "free d_a");
    checkCuda(cudaFree(d_b), "free d_b");
    checkCuda(cudaFree(d_c), "free d_c");

    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
