#include <cuda_runtime.h>

#include <vector>


__global__ void Conv2DKernel(const float* input, const float* filter, float* output, int width, int height) {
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


std::vector<float> runConv2d(const std::vector<float>& input, const std::vector<float>& filter, int width, int height) {
    std::vector<float> output(width * height);

    float* d_input = nullptr;
    float* d_filter = nullptr;
    float* d_output = nullptr;

    size_t image_bytes = static_cast<unsigned long long>(width) * height * sizeof(float);
    size_t filter_bytes = 9 * sizeof(float);

    cudaMalloc(&d_input, image_bytes);
    cudaMalloc(&d_filter, filter_bytes);
    cudaMalloc(&d_output, image_bytes);

    cudaMemcpy(d_input, input.data(), image_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_filter, filter.data(), filter_bytes, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks(
        (width + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (height + threadsPerBlock.y - 1) / threadsPerBlock.y
    );

    Conv2DKernel<<<numBlocks, threadsPerBlock>>>(d_input, d_filter, d_output, width, height);

    cudaMemcpy(output.data(), d_output, image_bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_filter);
    cudaFree(d_output);

    return output;
}
