#include "stack_resolver.hpp"

#include <cstdio>
#include <cstdlib>
#include <cxxabi.h>
#include <dlfcn.h>
#include <link.h>

namespace {

std::string remove_function_parameters(const std::string& name) {
    const size_t closing_parenthesis = name.rfind(')');
    if (closing_parenthesis == std::string::npos) return name;

    size_t depth = 0;
    for (size_t position = closing_parenthesis + 1; position > 0; --position) {
        const char current = name[position - 1];
        if (current == ')') {
            ++depth;
        } else if (current == '(') {
            --depth;
            if (depth == 0) {
                return name.substr(0, position - 1);
            }
        }
    }

    return name;
}

}  // namespace

void StackResolver::configure(uint32_t filter_mask) {
    filter_mask_ = filter_mask;
}

std::string StackResolver::clean_name(const char* mangled_name) const {
    if (!mangled_name) return "unknown";

    int status;
    char* demangled = abi::__cxa_demangle(mangled_name, nullptr, nullptr, &status);
    std::string name = (status == 0) ? demangled : mangled_name;
    if (status == 0) free(demangled);

    return remove_function_parameters(name);
}

FrameCategory StackResolver::get_frame_category(const std::string& name, const std::string& file,
                                                bool main_executable) const {
    if (!main_executable) {
        if (file.rfind("libcupti.so", 0) == 0 || file == "libcupti_prof.so")
            return FrameCategory::INTERNAL;
        if (file.rfind("libcudart.so", 0) == 0)
            return name.rfind("cuda", 0) == 0 ? FrameCategory::CUDA_API : FrameCategory::CUDA_RUNTIME;
        if (file.rfind("libcuda.so", 0) == 0 || file.rfind("libnvaci.so", 0) == 0)
            return FrameCategory::CUDA_DRIVER;
        if (file.rfind("libc.so", 0) == 0 || file.rfind("libpthread.so", 0) == 0 ||
            file.rfind("ld-linux-", 0) == 0)
            return FrameCategory::SYSTEM;
    }

    if (name.empty()) return main_executable ? FrameCategory::APP_OFFSET : FrameCategory::UNKNOWN;
    if (name == "_start") return FrameCategory::SYSTEM;

    return FrameCategory::APP;
}

std::string StackResolver::resolve(void* const* callstack, int frames,
                                   const std::string& kernel_name) {
    std::string full_path;

    for (int i = frames - 1; i >= 0; --i) {
        void* addr = callstack[i];

        if (symbol_cache_.find(addr) == symbol_cache_.end()) {
            Dl_info info{};
            void* extra = nullptr;
            if (dladdr1(addr, &info, &extra, RTLD_DL_LINKMAP) && info.dli_fname) {
                const auto* module = static_cast<const link_map*>(extra);
                const bool main_executable = module && module->l_name[0] == '\0';
                std::string file = info.dli_fname;
                file.erase(0, file.find_last_of('/') + 1);

                std::string name = info.dli_sname ? clean_name(info.dli_sname) : "";
                const auto category = get_frame_category(name, file, main_executable);
                if (name.empty()) {
                    const uintptr_t offset = reinterpret_cast<uintptr_t>(addr) -
                                             reinterpret_cast<uintptr_t>(info.dli_fbase);
                    char suffix[32];
                    snprintf(suffix, sizeof(suffix), "[+0x%lx]", offset);
                    name = file + suffix;
                }
                symbol_cache_[addr] = {name, category};
            } else {
                symbol_cache_[addr] = {"unknown", FrameCategory::UNKNOWN};
            }
        }

        const CachedFrame& frame = symbol_cache_[addr];

        if (!(filter_mask_ & frame.category)) continue;
        if (!kernel_name.empty() && kernel_name == frame.name) continue;

        if (!frame.name.empty()) full_path += frame.name + ";";
    }

    if (!kernel_name.empty()) {
        full_path += kernel_name;
    } else if (!full_path.empty() && full_path.back() == ';') {
        full_path.pop_back();
    }

    return full_path;
}
