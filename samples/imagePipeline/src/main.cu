#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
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

    __attribute__((noinline)) void run(bool optimized, cudaEvent_t* stages) {
        dim3 block(blockSize, blockSize), grid(1+(w-1)/blockSize, 1+(h-1)/blockSize);
        grayscale<<<grid, block>>>(rgb, gray, w, h);
        if (stages) check(cudaEventRecord(stages[0]));
        if (optimized) gaussianSeparable<<<grid, block>>>(gray, blur, w, h);
        else gaussianBlur<<<grid, block>>>(gray, blur, w, h);
        if (stages) check(cudaEventRecord(stages[1]));
        sobel<<<grid, block>>>(blur, gradient, w, h);
        if (stages) check(cudaEventRecord(stages[2]));
        threshold<<<grid, block>>>(gradient, mask, w, h);
        check(cudaGetLastError());
    }
};

static void save(const std::string& path, const void* device, size_t bytes) {
    std::vector<char> host(bytes);
    check(cudaMemcpy(host.data(), device, bytes, cudaMemcpyDeviceToHost));
    std::ofstream out(path, std::ios::binary);
    out.write(host.data(), bytes);
    out.close();
    if (!out) std::exit(1);
}

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::fprintf(stderr, "Usage: imagePipeline input.ppm baseline|optimized|compare [gpu|stages|transfer|dump-directory]\n");
        return 1;
    }
    std::string mode = argv[2], action = argc == 4 ? argv[3] : "gpu";
    bool compare = mode == "compare";
    if (!compare && mode != "baseline" && mode != "optimized") return 1;
    std::ifstream input(argv[1], std::ios::binary);
    std::string format;
    int w, h, maximum;
    if (!(input >> format >> w >> h >> maximum) || format != "P6" || maximum != 255 ||
        w < 1 || h < 1 || w > 16384 || h > 16384 || input.get() != '\n') {
        std::fprintf(stderr, "Expected binary PPM with 8-bit RGB and LF header\n");
        return 1;
    }
    size_t n = size_t(w) * h;
    std::vector<Byte> rgb(n*3), mask(n);
    if (!input.read(reinterpret_cast<char*>(rgb.data()), rgb.size())) return 1;
    Pipeline p{w, h};
    check(cudaMalloc(&p.rgb, n*3));
    check(cudaMalloc(&p.gray, n));
    check(cudaMalloc(&p.blur, n));
    check(cudaMalloc(&p.gradient, n*sizeof(unsigned short)));
    check(cudaMalloc(&p.mask, n));
    check(cudaMemcpy(p.rgb, rgb.data(), n*3, cudaMemcpyHostToDevice));
    cudaEvent_t ev[5];
    for (auto& e : ev) check(cudaEventCreate(&e));
    bool stages = action == "stages", transfer = action == "transfer";
    bool dump = !stages && !transfer && action != "gpu";
    if (dump && compare) return 1;
    std::printf("iteration\tmode\tmetric\tms\n");
    for (int i = dump ? 0 : -4; i < (dump ? 1 : 20); ++i) {
        for (int pass = 0; pass < (compare ? 2 : 1); ++pass) {
            bool optimized = compare ? (i+pass)%2 != 0 : mode == "optimized";
            check(cudaEventRecord(ev[0]));
            if (transfer) check(cudaMemcpy(p.rgb, rgb.data(), n*3, cudaMemcpyHostToDevice));
            p.run(optimized, stages ? ev+1 : nullptr);
            if (transfer) check(cudaMemcpy(mask.data(), p.mask, n, cudaMemcpyDeviceToHost));
            check(cudaEventRecord(ev[4]));
            check(cudaEventSynchronize(ev[4]));
            if (i < 0 || dump) continue;
            const char* names[] = {"grayscale", "gaussian", "sobel", "threshold"};
            for (int k = 0; k < (stages ? 4 : 1); ++k) {
                float ms;
                check(cudaEventElapsedTime(&ms, ev[k], ev[stages ? k+1 : 4]));
                std::printf("%d\t%s\t%s\t%.6f\n", i+1, optimized ? "optimized" : "baseline", stages ? names[k] : action.c_str(), ms);
            }
        }
    }
    if (dump) {
        save(action+"/gray.u8", p.gray, n);
        save(action+"/blur.u8", p.blur, n);
        save(action+"/gradient.u16", p.gradient, 2*n);
        save(action+"/mask.u8", p.mask, n);
    }
    for (auto e : ev) check(cudaEventDestroy(e));
    check(cudaFree(p.rgb));
    check(cudaFree(p.gray));
    check(cudaFree(p.blur));
    check(cudaFree(p.gradient));
    check(cudaFree(p.mask));
}
