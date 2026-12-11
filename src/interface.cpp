#include "profiler.hpp"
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
        printf("Usage: ./cuprof [options] <application> [args]\n\n");
        printf("Options:\n");
        printf("  -f, --freq <value>        Set sampling frequency in Hz (default: 99)\n");
        printf("  -p, --profile <name>      Set filtering profile (default: standard)\n");
        printf("  --stall-mode              Enable PC Sampling stall profiling (default: execution time)\n");
        printf("  --sampling-period <name>  Set PC Sampling period (default: low)\n");
        printf("                            Options: min, low, mid, high, max\n");
        printf("  --sampling-period-exp <n> Set period to 2^n GPU cycles (n: 5..31)\n");
        printf("  --activity-buffer-kb <n>  Set CUPTI activity buffer size in KB (default: 1024)\n");
        printf("  --folded-output <path>    Write folded profile to a file\n");
        printf("  --show-all-stalls         Show all stall reasons including STALL_NONE\n");
        printf("  -h, --help                Show this help message and exit\n");
        printf("\nProfiles:\n");
        printf("  minimal  - App code + CUDA API functions (cudaMalloc, cudaMemcpy, etc.)\n");
        printf("  standard - + System libraries (libc, pthread) [RECOMMENDED]\n");
        printf("  full     - + Driver/Runtime internals + Unknown functions\n");
        printf("  debug    - Everything including profiler overhead\n");
        printf("\nExamples:\n");
        printf("  ./cuprof -f 999 -p standard ./my_cuda_app\n");
        printf("  ./cuprof --stall-mode --sampling-period low ./my_cuda_app\n");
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
            } else if (strcmp(arg, "--stall-mode") == 0) {
                setenv("PTI_STALL_MODE", "1", 1);
                i += 1;
            } else if (strcmp(arg, "--sampling-period") == 0) {
                if (i + 1 < argc) {
                    std::string period = argv[i + 1];
                    if (period != "min" && period != "low" && period != "mid" && period != "high" && period != "max") {
                        fprintf(stderr, "Error: Invalid sampling period '%s'. Choose from: min, low, mid, high, max.\n", period.c_str());
                        exit(1);
                    }
                    setenv("PTI_SAMPLING_PERIOD", argv[i + 1], 1);
                    unsetenv("PTI_SAMPLING_PERIOD_EXP");
                    i += 2;
                } else {
                    fprintf(stderr, "Error: --sampling-period requires a value.\n");
                    Usage();
                    exit(1);
                }
            } else if (strcmp(arg, "--sampling-period-exp") == 0) {
                if (i + 1 < argc) {
                    char* end = nullptr;
                    long exponent = std::strtol(argv[i + 1], &end, 10);
                    if (end == argv[i + 1] || *end != '\0' ||
                        exponent < 5 || exponent > 31) {
                        fprintf(stderr, "Error: Sampling period exponent must be an integer from 5 to 31.\n");
                        exit(1);
                    }
                    setenv("PTI_SAMPLING_PERIOD_EXP", argv[i + 1], 1);
                    i += 2;
                } else {
                    fprintf(stderr, "Error: --sampling-period-exp requires a value.\n");
                    Usage();
                    exit(1);
                }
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
            } else if (strcmp(arg, "--folded-output") == 0) {
                if (i + 1 < argc && argv[i + 1][0] != '\0') {
                    FILE* output = std::fopen(argv[i + 1], "w");
                    if (output == nullptr) {
                        std::fprintf(
                            stderr,
                            "Error: Cannot open folded output file '%s'.\n",
                            argv[i + 1]
                        );
                        exit(1);
                    }
                    std::fclose(output);
                    setenv("PTI_FOLDED_OUTPUT", argv[i + 1], 1);
                    i += 2;
                } else {
                    fprintf(stderr, "Error: --folded-output requires a path.\n");
                    Usage();
                    exit(1);
                }
            } else if (strcmp(arg, "--show-all-stalls") == 0) {
                setenv("PTI_SHOW_ALL_STALLS", "1", 1);
                i += 1;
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
