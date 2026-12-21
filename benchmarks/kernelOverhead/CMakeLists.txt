add_executable(
    matrixMulOverhead
    matrixMul.cu
)

add_executable(
    softmaxOverhead
    softmax.cu
)

add_executable(
    vectorAddOverhead
    vectorAdd.cu
)

add_executable(
    geluOverhead
    gelu.cu
)

add_executable(
    conv2dOverhead
    conv2d.cu
)

add_executable(emptyKernelOverhead emptyKernel.cu)

set(samples_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../samples")
add_executable(addGeluOverhead
    addGeluMain.cpp
    addGelu.cu
    ${samples_dir}/vectorAdd/src/cuda/vectorAdd.cu
    ${samples_dir}/gelu/src/cuda/gelu.cu
)
target_include_directories(addGeluOverhead PRIVATE ${samples_dir}/addGelu/src)

add_executable(imagePipelineOverhead imagePipeline.cu)
target_include_directories(imagePipelineOverhead PRIVATE ${samples_dir}/imagePipeline/src)

foreach(target addGeluOverhead imagePipelineOverhead emptyKernelOverhead matrixMulOverhead softmaxOverhead vectorAddOverhead geluOverhead conv2dOverhead)
    set_property(
        TARGET ${target}
        PROPERTY CUDA_ARCHITECTURES "${PROFILER_SAMPLE_CUDA_ARCHITECTURES}"
    )

    target_link_libraries(
        ${target}
        PRIVATE CUDA::cudart
    )

    target_link_options(
        ${target}
        PRIVATE -rdynamic
    )
endforeach()
