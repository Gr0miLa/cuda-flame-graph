#include <cuda_runtime.h>

#include <cmath>
#include <climits>
#include <cstdlib>
#include <float.h>
#include <iostream>
#include <string>
#include <vector>


__global__ void SoftmaxKernel(const float* input, float* output, int columns) {
    __shared__ float values[256];

    int row = blockIdx.x;
    int tid = threadIdx.x;
    int row_offset = row * columns;

    float local_max = -FLT_MAX;
    for (int column = tid; column < columns; column += blockDim.x) {
        local_max = fmaxf(local_max, input[row_offset + column]);
    }

    values[tid] = local_max;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (tid < offset) {
            values[tid] = fmaxf(values[tid], values[tid + offset]);
        }
        __syncthreads();
    }

    float row_max = values[0];
    float local_sum = 0.0f;
    for (int column = tid; column < columns; column += blockDim.x) {
        local_sum += expf(input[row_offset + column] - row_max);
    }

    values[tid] = local_sum;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (tid < offset) {
            values[tid] += values[tid + offset];
        }
        __syncthreads();
    }

    float row_sum = values[0];
    for (int column = tid; column < columns; column += blockDim.x) {
        output[row_offset + column] =
            expf(input[row_offset + column] - row_max) / row_sum;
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
    int rows = 16384;
    int columns = 4096;
    int repeats = 10;

    for (int i = 1; i < argc; ++i) {
        std::string argument = argv[i];

        if (argument == "--rows" && i + 1 < argc) {
            rows = parsePositive(argv[++i], "--rows");
        } else if (argument == "--columns" && i + 1 < argc) {
            columns = parsePositive(argv[++i], "--columns");
        } else if (argument == "--repeats" && i + 1 < argc) {
            repeats = parsePositive(argv[++i], "--repeats");
        } else if (argument == "-h" || argument == "--help") {
            std::cout << "Usage: softmaxOverhead [--rows N] [--columns N] "
                      << "[--repeats N]\n";
            return EXIT_SUCCESS;
        } else {
            std::cerr << "Unknown or incomplete option: " << argument << '\n';
            return EXIT_FAILURE;
        }
    }

    size_t elements = static_cast<size_t>(rows) * columns;
    size_t bytes = elements * sizeof(float);

    std::vector<float> input(elements, 1.0f);
    std::vector<float> output(elements);

    float* d_input = nullptr;
    float* d_output = nullptr;
    checkCuda(cudaMalloc(&d_input, bytes), "cudaMalloc d_input");
    checkCuda(cudaMalloc(&d_output, bytes), "cudaMalloc d_output");
    checkCuda(cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice),
              "copy input to GPU");

    SoftmaxKernel<<<rows, 256>>>(d_input, d_output, columns);
    checkCuda(cudaGetLastError(), "warm-up kernel launch");
    checkCuda(cudaDeviceSynchronize(), "warm-up synchronization");

    cudaEvent_t start;
    cudaEvent_t stop;
    checkCuda(cudaEventCreate(&start), "create start event");
    checkCuda(cudaEventCreate(&stop), "create stop event");
    checkCuda(cudaEventRecord(start), "record start event");

    for (int i = 0; i < repeats; ++i) {
        SoftmaxKernel<<<rows, 256>>>(d_input, d_output, columns);
    }

    checkCuda(cudaEventRecord(stop), "record stop event");
    checkCuda(cudaEventSynchronize(stop), "wait for stop event");

    float total_ms = 0.0f;
    checkCuda(cudaEventElapsedTime(&total_ms, start, stop), "measure time");
    std::cerr << "SoftmaxKernel rows=" << rows
              << " columns=" << columns
              << " repeats=" << repeats
              << " total_ms=" << total_ms
              << " average_ms=" << total_ms / repeats << '\n';

    checkCuda(cudaMemcpy(output.data(), d_output, bytes, cudaMemcpyDeviceToHost),
              "copy result to CPU");
    float expected = 1.0f / columns;
    bool correct = std::abs(output[0] - expected) < 0.000001f &&
                   std::abs(output[elements - 1] - expected) < 0.000001f;

    checkCuda(cudaEventDestroy(start), "destroy start event");
    checkCuda(cudaEventDestroy(stop), "destroy stop event");
    checkCuda(cudaFree(d_input), "free d_input");
    checkCuda(cudaFree(d_output), "free d_output");

    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
