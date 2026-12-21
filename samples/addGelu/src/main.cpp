#include <charconv>
#include <cstdio>
#include <string_view>
#include <vector>

void runAddGelu(const float* a, const float* b, float* output, int size, bool fused);

bool parsePositive(std::string_view text, int& value) {
    const char* end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end && value > 0;
}

int main(int argc, char** argv) {
    std::string_view mode = "separate";
    int size = 1 << 24;
    const char* usage = "Usage: addGelu [--mode separate|fused] [--size N]\n";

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
        if (option == "--mode" && (value == "separate" || value == "fused")) {
            mode = value;
        } else if (option == "--size" && parsePositive(value, size)) {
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

    std::vector<float> output(size);
    runAddGelu(a.data(), b.data(), output.data(), size, mode == "fused");
    std::printf("output[0] = %g, output[%d] = %g\n", output.front(), size-1, output.back());
    return 0;
}
