llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-kv-pager.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(llama PUBLIC ../include)

# page sparse attention K/V blocks through an MFlashKV block cache, see llama-kv-pager.h
set(LLAMA_MFLASHKV_DIR "" CACHE PATH "llama: path to an MFlashKV checkout, enables the K/V pager")
if (LLAMA_MFLASHKV_DIR)
    target_include_directories(llama PRIVATE ${LLAMA_MFLASHKV_DIR}/include)
    target_compile_definitions(llama PRIVATE LLAMA_KV_PAGER)

    # the store on same-host SSDs that the GPU drives, if MFlashKV's `make cuda-local` was run
    set(LLAMA_MFLASHKV_CUDA_LOCAL ${LLAMA_MFLASHKV_DIR}/build/cuda-local/libmflashkv_cuda_local.a)
    if (GGML_CUDA AND EXISTS ${LLAMA_MFLASHKV_CUDA_LOCAL})
        find_package(CUDAToolkit REQUIRED)
        target_link_libraries(llama PRIVATE ${LLAMA_MFLASHKV_CUDA_LOCAL} CUDA::cudart CUDA::cuda_driver)
        target_compile_definitions(llama PRIVATE LLAMA_KV_PAGER_SSD)
        message(STATUS "K/V pager: SSD store from ${LLAMA_MFLASHKV_CUDA_LOCAL}")
    endif()

    # the same store for Radeon GPUs, if MFlashKV's `make hip` was run
    set(LLAMA_MFLASHKV_HIP_ARCH "gfx1201" CACHE STRING "llama: GPU architecture MFlashKV's HIP library was built for")
    set(LLAMA_MFLASHKV_HIP ${LLAMA_MFLASHKV_DIR}/build/hip/${LLAMA_MFLASHKV_HIP_ARCH}/libmflashkv_hip.a)
    if (GGML_HIP AND EXISTS ${LLAMA_MFLASHKV_HIP})
        find_package(hip REQUIRED)
        find_package(hsa-runtime64 REQUIRED)
        target_link_libraries(llama PRIVATE ${LLAMA_MFLASHKV_HIP} hip::host hsa-runtime64::hsa-runtime64)
        target_compile_definitions(llama PRIVATE LLAMA_KV_PAGER_SSD LLAMA_KV_PAGER_SSD_HIP)
        message(STATUS "K/V pager: SSD store from ${LLAMA_MFLASHKV_HIP}")
    endif()
endif()
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
