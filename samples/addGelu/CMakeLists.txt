add_executable(addGelu
    src/main.cpp
    src/cuda/addGelu.cu
    ../vectorAdd/src/cuda/vectorAdd.cu
    ../gelu/src/cuda/gelu.cu
)
set_property(TARGET addGelu PROPERTY CUDA_ARCHITECTURES
    "${PROFILER_SAMPLE_CUDA_ARCHITECTURES}")
target_link_libraries(addGelu PRIVATE CUDA::cudart)
target_link_options(addGelu PRIVATE -rdynamic)
