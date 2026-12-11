add_executable(
    conv2d
    src/main.cpp
    src/cuda/conv2d.cu
)
set_property(TARGET conv2d PROPERTY CUDA_ARCHITECTURES
    "${PROFILER_SAMPLE_CUDA_ARCHITECTURES}")

target_include_directories(conv2d PRIVATE
    ${CUDAToolkit_INCLUDE_DIRS}
    src
)
target_link_libraries(conv2d PRIVATE
    CUDA::cudart
)
target_link_options(conv2d PRIVATE -rdynamic)
