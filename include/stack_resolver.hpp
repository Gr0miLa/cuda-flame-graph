#ifndef STACK_RESOLVER_HPP
#define STACK_RESOLVER_HPP

#include <cstdint>
#include <string>
#include <unordered_map>

enum FrameCategory : uint32_t {
    APP          = 1u << 0,
    APP_OFFSET   = 1u << 1,
    CUDA_API     = 1u << 2,
    CUDA_DRIVER  = 1u << 3,
    CUDA_RUNTIME = 1u << 4,
    SYSTEM       = 1u << 5,
    INTERNAL     = 1u << 6,
    UNKNOWN      = 1u << 7
};

constexpr uint32_t PROFILE_MINIMAL = FrameCategory::APP | FrameCategory::CUDA_API;
constexpr uint32_t PROFILE_STANDARD = PROFILE_MINIMAL | FrameCategory::APP_OFFSET;
constexpr uint32_t PROFILE_FULL = PROFILE_STANDARD | FrameCategory::SYSTEM | FrameCategory::UNKNOWN |
                                  FrameCategory::CUDA_DRIVER | FrameCategory::CUDA_RUNTIME;
constexpr uint32_t PROFILE_DEBUG = PROFILE_FULL | FrameCategory::INTERNAL;

struct CachedFrame {
    std::string name;
    FrameCategory category;
};

class StackResolver {
public:
    void configure(uint32_t filter_mask);

    std::string resolve(void* const* callstack, int frames,
                        const std::string& kernel_name = "");
    std::string clean_name(const char* mangled_name) const;

private:
    FrameCategory get_frame_category(const std::string& name, const std::string& file,
                                     bool main_executable) const;

    uint32_t filter_mask_ = PROFILE_STANDARD;
    std::unordered_map<void*, CachedFrame> symbol_cache_;
};

#endif  // STACK_RESOLVER_HPP
