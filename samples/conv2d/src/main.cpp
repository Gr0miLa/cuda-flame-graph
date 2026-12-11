#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>


std::vector<float> runConv2d(
    const std::vector<float>& input,
    const std::vector<float>& filter,
    int width,
    int height
);


int main() {
    int width = 4096;
    int height = 4096;

    std::vector<float> input(width * height);
    std::vector<float> filter = {
         0.0f, -1.0f,  0.0f,
        -1.0f,  5.0f, -1.0f,
         0.0f, -1.0f,  0.0f
    };

    for (float& value : input) {
        value = static_cast<float>(rand()) / RAND_MAX;
    }

    std::vector<float> output = runConv2d(input, filter, width, height);

    int x = width / 2;
    int y = height / 2;
    float expected =
        -input[(y - 1) * width + x]
        -input[y * width + x - 1]
        +5.0f * input[y * width + x]
        -input[y * width + x + 1]
        -input[(y + 1) * width + x];

    if (std::abs(output[y * width + x] - expected) > 0.0001f) {
        std::cerr << "Conv2D result is incorrect\n";
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
