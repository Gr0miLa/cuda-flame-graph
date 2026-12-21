#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <vector>

void runAddGelu(const float* a, const float* b, float* separate, float* fused,
                int size, int iterations);

bool parsePositive(std::string_view text, int& value) {
    const char* end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end && value > 0;
}

int main(int argc, char** argv) {
    std::string_view mode = "compare";
    int size = 1 << 24;
    int iterations = 20;
    const char* usage = "Usage: addGeluOverhead [--mode separate|fused|compare] [--size N] [--iterations N]\n";

    for (int i = 1; i < argc; ++i) {
        std::string_view option = argv[i];
        if (option == "--help" || option == "-h") {
            std::printf("%s", usage);
            return 0;
        }
        if (++i == argc) {
            std::fprintf(stderr, "%s", usage);
            return 1;
        }
        std::string_view value = argv[i];
        if (option == "--mode" && (value == "separate" || value == "fused" || value == "compare")) {
            mode = value;
        } else if (option == "--size" && parsePositive(value, size)) {
            continue;
        } else if (option == "--iterations" && parsePositive(value, iterations)) {
            continue;
        } else {
            std::fprintf(stderr, "%s", usage);
            return 1;
        }
    }

    std::vector<float> a(size), b(size);
    for (int i = 0; i < size; ++i) {
        a[i] = (i % 1021 - 510) / 256.0f;
        b[i] = (i % 251 - 125) / 128.0f;
    }

    std::vector<float> separate, fused;
    if (mode != "fused") separate.resize(size);
    if (mode != "separate") fused.resize(size);
    runAddGelu(a.data(), b.data(), separate.empty() ? nullptr : separate.data(),
               fused.empty() ? nullptr : fused.data(), size, iterations);

    if (mode == "compare") {
        float maxError = 0;
        double maxCpuError = 0;
        int differences = 0;
        for (int i = 0; i < size; ++i) {
            if (!std::isfinite(separate[i]) || !std::isfinite(fused[i])) {
                std::fprintf(stderr, "Non-finite result at index %d\n", i);
                return 1;
            }
            differences += separate[i] != fused[i];
            maxError = std::max(maxError, std::abs(separate[i] - fused[i]));
            double x = static_cast<double>(a[i]) + b[i];
            double reference = 0.5 * x * (1.0 + std::tanh(0.7978845608 * (x + 0.044715 * x * x * x)));
            maxCpuError = std::max({maxCpuError, std::abs(reference - separate[i]),
                                   std::abs(reference - fused[i])});
        }
        std::fprintf(stderr, "Max absolute difference: %g\n", maxError);
        std::fprintf(stderr, "Different elements: %d\nMax CPU error: %.9g\n", differences, maxCpuError);
        if (maxError > 1e-5f || maxCpuError > 1e-5) return 1;
    }
    return 0;
}
