#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>


__global__ void ProfilerWarmupKernel() {}

__global__ void Conv2DKernel(
    const float* input,
    const float* filter,
    float* output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float sum = 0.0f;

    for (int filter_y = -1; filter_y <= 1; ++filter_y) {
        for (int filter_x = -1; filter_x <= 1; ++filter_x) {
            int input_x = x + filter_x;
            int input_y = y + filter_y;

            if (input_x >= 0 && input_x < width &&
                input_y >= 0 && input_y < height) {
                int filter_index = (filter_y + 1) * 3 + filter_x + 1;
                sum += input[input_y * width + input_x] * filter[filter_index];
            }
        }
    }

    output[y * width + x] = sum;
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
    int width = 4096;
    int height = 4096;
    int launches = 1;
    bool steady_mode = false;

    for (int i = 1; i < argc; ++i) {
        std::string argument = argv[i];

        if (argument == "--width" && i + 1 < argc) {
            width = parsePositive(argv[++i], "--width");
        } else if (argument == "--height" && i + 1 < argc) {
            height = parsePositive(argv[++i], "--height");
        } else if (argument == "--launches" && i + 1 < argc) {
            launches = parsePositive(argv[++i], "--launches");
        } else if (argument == "--mode" && i + 1 < argc) {
            std::string mode = argv[++i];
            if (mode == "steady") steady_mode = true;
            else if (mode != "cold") {
                std::cerr << "Mode must be cold or steady\n";
                return EXIT_FAILURE;
            }
        } else if (argument == "-h" || argument == "--help") {
            std::cout << "Usage: conv2dOverhead [--width N] [--height N] "
                      << "[--launches N] [--mode cold|steady]\n";
            return EXIT_SUCCESS;
        } else {
            std::cerr << "Unknown or incomplete option: " << argument << '\n';
            return EXIT_FAILURE;
        }
    }

    size_t elements = static_cast<size_t>(width) * height;
    size_t image_bytes = elements * sizeof(float);
    size_t filter_bytes = 9 * sizeof(float);

    std::vector<float> input(elements, 1.0f);
    std::vector<float> filter = {
         0.0f, -1.0f,  0.0f,
        -1.0f,  5.0f, -1.0f,
         0.0f, -1.0f,  0.0f
    };
    std::vector<float> output(elements);

    float* d_input = nullptr;
    float* d_filter = nullptr;
    float* d_output = nullptr;
    checkCuda(cudaMalloc(&d_input, image_bytes), "cudaMalloc d_input");
    checkCuda(cudaMalloc(&d_filter, filter_bytes), "cudaMalloc d_filter");
    checkCuda(cudaMalloc(&d_output, image_bytes), "cudaMalloc d_output");
    checkCuda(cudaMemcpy(d_input, input.data(), image_bytes, cudaMemcpyHostToDevice),
              "copy input to GPU");
    checkCuda(cudaMemcpy(d_filter, filter.data(), filter_bytes, cudaMemcpyHostToDevice),
              "copy filter to GPU");

    dim3 threads(16, 16);
    dim3 blocks(
        (width + threads.x - 1) / threads.x,
        (height + threads.y - 1) / threads.y
    );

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

    for (int i = 0; i < launches; ++i) {
        Conv2DKernel<<<blocks, threads>>>(d_input, d_filter, d_output, width, height);
    }

    checkCuda(cudaGetLastError(), "measured kernel launch");
    checkCuda(cudaEventRecord(stop), "record stop event");
    checkCuda(cudaEventSynchronize(stop), "wait for stop event");

    float kernel_ms = 0.0f;
    checkCuda(cudaEventElapsedTime(&kernel_ms, start, stop), "measure time");
    std::cerr << "Conv2DKernel width=" << width
              << " height=" << height
              << " mode=" << (steady_mode ? "steady" : "cold")
              << " launches=" << launches
              << " mean_ms=" << kernel_ms / launches
              << " kernel_ms=" << kernel_ms << '\n';

    checkCuda(cudaMemcpy(output.data(), d_output, image_bytes, cudaMemcpyDeviceToHost),
              "copy result to CPU");
    int center = (height / 2) * width + width / 2;
    bool correct = std::abs(output[center] - 1.0f) < 0.0001f
        && std::abs(output[0] - 3.0f) < 0.0001f;

    checkCuda(cudaEventDestroy(start), "destroy start event");
    checkCuda(cudaEventDestroy(stop), "destroy stop event");
    checkCuda(cudaFree(d_input), "free d_input");
    checkCuda(cudaFree(d_filter), "free d_filter");
    checkCuda(cudaFree(d_output), "free d_output");

    return correct ? EXIT_SUCCESS : EXIT_FAILURE;
}
