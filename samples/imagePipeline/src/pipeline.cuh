#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

using Byte = unsigned char;

static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

__global__ void grayscale(const Byte* rgb, Byte* gray, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int i = y * w + x;
    gray[i] = (77 * rgb[3*i] + 150 * rgb[3*i+1] + 29 * rgb[3*i+2] + 128) >> 8;
}

__device__ int pixel(const Byte* image, int x, int y, int w, int h) {
    return image[min(max(y, 0), h-1) * w + min(max(x, 0), w-1)];
}

__global__ void gaussianBlur(const Byte* input, Byte* output, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    constexpr int weights[] = {1, 4, 6, 4, 1};
    int sum = 0;
    for (int j = 0; j < 5; ++j)
        for (int i = 0; i < 5; ++i)
            sum += weights[i] * weights[j] * pixel(input, x+i-2, y+j-2, w, h);
    output[y*w+x] = (sum + 128) >> 8;
}

constexpr int blockSize = 16;

__global__ void gaussianSeparable(const Byte* input, Byte* output, int w, int h) {
    constexpr int weights[] = {1, 4, 6, 4, 1};
    __shared__ int horizontal[blockSize+4][blockSize];
    int tx = threadIdx.x, ty = threadIdx.y;
    int x = blockIdx.x * blockSize + tx;
    int y0 = blockIdx.y * blockSize;
    for (int row = ty; row < blockSize+4; row += blockSize) {
        int sum = 0;
        for (int i = 0; i < 5; ++i)
            sum += weights[i] * pixel(input, x+i-2, y0+row-2, w, h);
        horizontal[row][tx] = sum;
    }
    __syncthreads();

    int y = y0 + ty;
    if (x >= w || y >= h) return;
    int sum = 0;
    for (int j = 0; j < 5; ++j)
        sum += weights[j] * horizontal[ty+j][tx];
    output[y*w+x] = (sum + 128) >> 8;
}

__global__ void sobel(const Byte* input, unsigned short* gradient, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int a = pixel(input, x-1, y-1, w, h);
    int b = pixel(input, x, y-1, w, h);
    int c = pixel(input, x+1, y-1, w, h);
    int d = pixel(input, x-1, y, w, h);
    int f = pixel(input, x+1, y, w, h);
    int g = pixel(input, x-1, y+1, w, h);
    int k = pixel(input, x, y+1, w, h);
    int l = pixel(input, x+1, y+1, w, h);
    int gx = c + 2*f + l - a - 2*d - g;
    int gy = g + 2*k + l - a - 2*b - c;
    gradient[y*w+x] = abs(gx) + abs(gy);
}

__global__ void threshold(const unsigned short* gradient, Byte* mask, int w, int h) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h) mask[y*w+x] = gradient[y*w+x] >= 128 ? 255 : 0;
}

struct Pipeline {
    int w, h;
    Byte *rgb, *gray, *blur, *mask;
    unsigned short* gradient;

    __attribute__((noinline)) void run(bool optimized, const std::function<void(int)>& stageDone = {}) {
        dim3 block(blockSize, blockSize), grid(1+(w-1)/blockSize, 1+(h-1)/blockSize);
        grayscale<<<grid, block>>>(rgb, gray, w, h);
        if (stageDone) stageDone(0);
        if (optimized) gaussianSeparable<<<grid, block>>>(gray, blur, w, h);
        else gaussianBlur<<<grid, block>>>(gray, blur, w, h);
        if (stageDone) stageDone(1);
        sobel<<<grid, block>>>(blur, gradient, w, h);
        if (stageDone) stageDone(2);
        threshold<<<grid, block>>>(gradient, mask, w, h);
        check(cudaGetLastError());
    }

    void release() {
        check(cudaFree(rgb));
        check(cudaFree(gray));
        check(cudaFree(blur));
        check(cudaFree(gradient));
        check(cudaFree(mask));
    }
};

static Pipeline loadImage(const char* path, std::vector<Byte>& rgb) {
    std::ifstream input(path, std::ios::binary);
    std::string format;
    int w, h, maximum;
    if (!(input >> format >> w >> h >> maximum) || format != "P6" || maximum != 255 ||
        w < 1 || h < 1 || w > 16384 || h > 16384 || input.get() != '\n') {
        std::fprintf(stderr, "Expected binary PPM with 8-bit RGB and LF header\n");
        std::exit(1);
    }
    size_t n = size_t(w) * h;
    rgb.resize(n*3);
    if (!input.read(reinterpret_cast<char*>(rgb.data()), rgb.size())) std::exit(1);
    Pipeline p{w, h};
    check(cudaMalloc(&p.rgb, n*3));
    check(cudaMalloc(&p.gray, n));
    check(cudaMalloc(&p.blur, n));
    check(cudaMalloc(&p.gradient, n*sizeof(unsigned short)));
    check(cudaMalloc(&p.mask, n));
    check(cudaMemcpy(p.rgb, rgb.data(), n*3, cudaMemcpyHostToDevice));
    return p;
}
