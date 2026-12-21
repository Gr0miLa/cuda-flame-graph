add_executable(imagePipeline src/main.cu)
set_property(TARGET imagePipeline PROPERTY CUDA_ARCHITECTURES
    "${PROFILER_SAMPLE_CUDA_ARCHITECTURES}")
target_link_libraries(imagePipeline PRIVATE CUDA::cudart)
target_link_options(imagePipeline PRIVATE -rdynamic)
