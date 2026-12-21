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

foreach(target emptyKernelOverhead matrixMulOverhead softmaxOverhead vectorAddOverhead geluOverhead conv2dOverhead)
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
