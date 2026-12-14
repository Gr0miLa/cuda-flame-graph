#include "profiler.hpp"
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" {

    __attribute__((constructor))
    void init_trace() {
        CudaProfiler::instance().init();
    }

    __attribute__((destructor))
    void finalize_trace() {
        if (!CudaProfiler::instance().is_initialized()) return;

        FILE* output = stdout;
        const char* output_path = std::getenv("PTI_FOLDED_OUTPUT");

        if (output_path != nullptr && output_path[0] != '\0') {
            output = std::fopen(output_path, "w");
            if (output == nullptr) {
                std::fprintf(
                    stderr,
                    "Error: Cannot open folded output file '%s'.\n",
                    output_path
                );
            }
        }

        CudaProfiler::instance().finalize(output);

        if (output != nullptr && output != stdout) {
            if (std::fclose(output) != 0) {
                std::fprintf(
                    stderr,
                    "Warning: Failed to close folded output file '%s'.\n",
                    output_path
                );
            }
        }
    }

    void SetToolEnv() {
        setenv("PTI_ENABLE", "1", 1);
    }

    void Usage() {
        printf("CUDA C++ Profiler Loader\n");
        printf("Usage: ./cuprof [options] [--] <application> [args]\n\n");
        printf("Profiling:\n");
        printf("  --stall-mode              Enable GPU PC sampling (default)\n");
        printf("  --non-stall               Measure kernel time and sample CPU with perf\n");
        printf("  -p, --profile <name>      Filter CPU frames (default: standard)\n");
        printf("    minimal                 Named application frames and CUDA API\n");
        printf("    standard                Also keep main executable offsets\n");
        printf("    full                    Also keep system, driver, runtime and unknown frames\n");
        printf("  -s, --sampling-period <N> Stall mode: 2^N GPU cycles, N = 5..31 (default: 12, 4096 cycles)\n");
        printf("  -o, --output <path>       Write folded profile to a file\n");
        printf("  -h, --help                Show this help message and exit\n");
        printf("\nCPU sampling (--non-stall only):\n");
        printf("  -f, --freq <Hz>           Set CPU sampling frequency (default: 99 Hz)\n");
        printf("\nExperiments and diagnostics:\n");
        printf("  -s, --sampling-period <name>  GPU-specific preset: min, low, mid, high, max\n");
        printf("  --activity-buffer-kb <n>  Set CUPTI activity buffer size in KiB (default: 1024)\n");
        printf("  --show-all-stalls         Include NONE and INVALID with positive latencySamples\n");
        printf("  --profile debug           Include CUPTI and profiler internals\n");
        printf("\nExamples:\n");
        printf("  ./cuprof ./my_cuda_app\n");
        printf("  ./cuprof -s 15 -o run.folded -- ./my_cuda_app\n");
        printf("  ./cuprof --non-stall -f 99 ./my_cuda_app\n");
    }

    int ParseArgs(int argc, char* argv[]) {
        int i = 1;
        while (i < argc) {
            const char* arg = argv[i];

            if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
                Usage();
                exit(0);
            } else if (strcmp(arg, "-f") == 0 || strcmp(arg, "--freq") == 0) {
                if (i + 1 < argc) {
                    int f = std::atoi(argv[i + 1]);
                    if (f <= 0) {
                        fprintf(stderr, "Error: Frequency must be a positive integer.\n");
                        exit(1);
                    }
                    setenv("PTI_FREQ", argv[i + 1], 1);
                    i += 2;
                } else {
                    fprintf(stderr, "Error: %s requires a value.\n", arg);
                    Usage();
                    exit(1);
                }
            } else if (strcmp(arg, "-p") == 0 || strcmp(arg, "--profile") == 0) {
                if (i + 1 < argc) {
                    std::string prof = argv[i + 1];
                    if (prof != "minimal" && prof != "standard" && prof != "full" && prof != "debug") {
                        fprintf(stderr, "Error: Invalid profile '%s'. Choose from: minimal, standard, full, debug.\n", prof.c_str());
                        exit(1);
                    }
                    setenv("PTI_PROFILE", argv[i + 1], 1);
                    i += 2;
                } else {
                    fprintf(stderr, "Error: %s requires a value.\n", arg);
                    Usage();
                    exit(1);
                }
            } else if (strcmp(arg, "--stall-mode") == 0 || strcmp(arg, "--non-stall") == 0) {
                setenv("PTI_STALL_MODE", strcmp(arg, "--stall-mode") == 0 ? "1" : "0", 1);
                i += 1;
            } else if (strcmp(arg, "-s") == 0 || strcmp(arg, "--sampling-period") == 0) {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Error: %s requires a value.\n", arg);
                    exit(1);
                }
                const std::string period = argv[i + 1];
                if (period == "min" || period == "low" || period == "mid" ||
                    period == "high" || period == "max") {
                    setenv("PTI_SAMPLING_PERIOD", period.c_str(), 1);
                    unsetenv("PTI_SAMPLING_PERIOD_EXP");
                } else {
                    unsigned exponent = 0;
                    const char* end = period.data() + period.size();
                    const auto result = std::from_chars(period.data(), end, exponent);
                    if (result.ec != std::errc{} || result.ptr != end || exponent < 5 || exponent > 31) {
                        fprintf(stderr, "Error: Invalid sampling period '%s'. Expected 5..31 or min, low, mid, high, max.\n",
                                period.c_str());
                        exit(1);
                    }
                    setenv("PTI_SAMPLING_PERIOD_EXP", period.c_str(), 1);
                    unsetenv("PTI_SAMPLING_PERIOD");
                }
                i += 2;
            } else if (strcmp(arg, "--activity-buffer-kb") == 0) {
                if (i + 1 < argc) {
                    char* end = nullptr;
                    long buffer_kb = std::strtol(argv[i + 1], &end, 10);

                    if (end == argv[i + 1] || *end != '\0' ||
                        buffer_kb < 4 || buffer_kb > 65536) {
                        fprintf(
                            stderr,
                            "Error: Activity buffer size must be from 4 to 65536 KB.\n"
                        );
                        exit(1);
                    }

                    setenv("PTI_ACTIVITY_BUFFER_KB", argv[i + 1], 1);
                    i += 2;
                } else {
                    fprintf(
                        stderr,
                        "Error: --activity-buffer-kb requires a value.\n"
                    );
                    Usage();
                    exit(1);
                }
            } else if (strcmp(arg, "-o") == 0 || strcmp(arg, "--output") == 0) {
                if (i + 1 < argc && argv[i + 1][0] != '\0') {
                    setenv("PTI_FOLDED_OUTPUT", argv[i + 1], 1);
                    i += 2;
                } else {
                    fprintf(stderr, "Error: %s requires a path.\n", arg);
                    Usage();
                    exit(1);
                }
            } else if (strcmp(arg, "--show-all-stalls") == 0) {
                setenv("PTI_SHOW_ALL_STALLS", "1", 1);
                i += 1;
            } else if (strcmp(arg, "--") == 0) {
                if (i + 1 == argc) {
                    fprintf(stderr, "Error: Expected an application after --.\n");
                    exit(1);
                }
                return i + 1;
            } else if (arg[0] != '-') {
                break;
            } else {
                fprintf(stderr, "Error: Unknown option %s\n", arg);
                Usage();
                exit(1);
            }
        }

        return i;
    }
}
