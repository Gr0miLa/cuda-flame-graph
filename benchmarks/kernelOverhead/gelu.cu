#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>


__global__ void GELUKernel(const float* input, float* output, int size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < size) {
        float x = input[index];
        float x3 = x * x * x;
        float inner = 0.7978845608f * (x + 0.044715f * x3);
        output[index] = 0.5f * x * (1.0f + tanhf(inner));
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
    int repeats = 10;

    for (int i = 1; i < argc; ++i) {
        std::string argument = argv[i];

        if (argument == "--size" && i + 1 < argc) {
            size = parsePositive(argv[++i], "--size");
        } else if (argument == "--repeats" && i + 1 < argc) {
            repeats = parsePositive(argv[++i], "--repeats");
        } else if (argument == "-h" || argument == "--help") {
            std::cout << "Usage: geluOverhead [--size N] [--repeats N]\n";
            return EXIT_SUCCESS;
        } else {
            std::cerr << "Unknown or incomplete option: " << argument << '\n';
            return EXIT_FAILURE;
        }
    }

    size_t bytes = static_cast<size_t>(size) * sizeof(float);
    std::vector<float> input(size, 1.0f);
    std::vector<float> output(size);

    float* d_input = nullptr;
    float* d_output = nullptr;
    checkCuda(cudaMalloc(&d_input, bytes), "cudaMalloc d_input");
    checkCuda(cudaMalloc(&d_output, bytes), "cudaMalloc d_output");
    checkCuda(cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice),
              "copy input to GPU");

    int threads = 256;
    int blocks = (size + threads - 1) / threads;

    GELUKernel<<<blocks, threads>>>(d_input, d_output, size);
    checkCuda(cudaGetLastError(), "warm-up kernel launch");
    checkCuda(cudaDeviceSynchronize(), "warm-up synchronization");

    cudaEvent_t start;
    cudaEvent_t stop;
    checkCuda(cudaEventCreate(&start), "create start event");
    checkCuda(cudaEventCreate(&stop), "create stop event");
    checkCuda(cudaEventRecord(start), "record start event");

    for (int i = 0; i < repeats; ++i) {
        GELUKernel<<<blocks, threads>>>(d_input, d_output, size);
    }

    checkCuda(cudaGetLastError(), "measured kernel launch");
    checkCuda(cudaEventRecord(stop), "record stop event");
    checkCuda(cudaEventSynchronize(stop), "wait for stop event");

    float total_ms = 0.0f;
    checkCuda(cudaEventElapsedTime(&total_ms, start, stop), "measure time");
    std::cerr << "GELUKernel size=" << size
              << " repeats=" << repeats
              << " total_ms=" << total_ms
              << " average_ms=" << total_ms / repeats << '\n';

    checkCuda(cudaMemcpy(output.data(), d_output, bytes, cudaMemcpyDeviceToHost),
              "copy result to CPU");
    float x = 1.0f;
    float expected = 0.5f * x *
        (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
    bool correct = std::abs(output[0] - expected) < 0.0001f &&
                   std::abs(output[size - 1] - expected) < 0.0001f;

    checkCuda(cudaEventDestroy(start), "destroy start event");
    checkCuda(cudaEventDestroy(stop), "destroy stop event");
    checkCuda(cudaFree(d_input), "free d_input");
    checkCuda(cudaFree(d_output), "free d_output");

    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
