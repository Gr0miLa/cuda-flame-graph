#include "pipeline.cuh"

__global__ void ProfilerWarmupKernel() {}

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
        std::fprintf(stderr, "Usage: imagePipelineOverhead input.ppm baseline|optimized|compare [gpu|stages|transfer|cold|steady|dump-directory]\n");
        return 1;
    }
    std::string mode = argv[2], action = argc == 4 ? argv[3] : "gpu";
    bool compare = mode == "compare";
    if (!compare && mode != "baseline" && mode != "optimized") return 1;
    std::vector<Byte> rgb;
    Pipeline p = loadImage(argv[1], rgb);
    int w = p.w, h = p.h;
    size_t n = size_t(w) * h;
    std::vector<Byte> mask(n);
    cudaEvent_t ev[5];
    for (auto& e : ev) check(cudaEventCreate(&e));
    bool single = action == "cold" || action == "steady";
    if (single && compare) return 1;
    if (action == "steady") {
        ProfilerWarmupKernel<<<1, 1>>>();
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
    }
    bool stages = single || action == "stages", transfer = action == "transfer";
    bool dump = !stages && !transfer && action != "gpu";
    if (dump && compare) return 1;
    std::printf("iteration\tmode\tmetric\tms\n");
    for (int i = (dump || single) ? 0 : -4; i < (dump || single ? 1 : 20); ++i) {
        for (int pass = 0; pass < (compare ? 2 : 1); ++pass) {
            bool optimized = compare ? (i+pass)%2 != 0 : mode == "optimized";
            check(cudaEventRecord(ev[0]));
            if (transfer) check(cudaMemcpy(p.rgb, rgb.data(), n*3, cudaMemcpyHostToDevice));
            p.run(optimized, [&](int stage) {
                if (stages) check(cudaEventRecord(ev[stage+1]));
            });
            if (transfer) check(cudaMemcpy(mask.data(), p.mask, n, cudaMemcpyDeviceToHost));
            check(cudaEventRecord(ev[4]));
            check(cudaEventSynchronize(ev[4]));
            if (i < 0 || dump) continue;
            if (single) {
                float ms;
                check(cudaEventElapsedTime(&ms, ev[0], ev[4]));
                std::fprintf(stderr, "imagePipeline width=%d height=%d mode=%s kernel_ms=%.6f\n",
                             w, h, action.c_str(), ms);
            }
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
    p.release();
}
