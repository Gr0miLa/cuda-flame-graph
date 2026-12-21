#include "pipeline.cuh"

int main(int argc, char** argv) {
    std::string mode = argc > 2 ? argv[2] : "baseline";
    if (argc < 2 || (argc > 3 && (argc != 5 || std::string(argv[3]) != "--output")) ||
        (mode != "baseline" && mode != "optimized")) {
        std::fprintf(stderr, "Usage: imagePipeline input.ppm [baseline|optimized [--output output.pgm]]\n");
        return 1;
    }

    std::vector<Byte> rgb;
    Pipeline p = loadImage(argv[1], rgb);
    std::vector<Byte> mask(size_t(p.w) * p.h);
    p.run(mode == "optimized");
    check(cudaMemcpy(mask.data(), p.mask, mask.size(), cudaMemcpyDeviceToHost));
    p.release();

    if (argc == 5) {
        std::ofstream out(argv[4], std::ios::binary);
        out << "P5\n" << p.w << " " << p.h << "\n255\n";
        out.write(reinterpret_cast<const char*>(mask.data()), mask.size());
        out.close();
        if (!out) {
            std::fprintf(stderr, "Failed to write output image\n");
            return 1;
        }
    }
    std::printf("Processed %dx%d pixels\n", p.w, p.h);
}
