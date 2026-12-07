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

foreach(target matrixMulOverhead softmaxOverhead vectorAddOverhead)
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
