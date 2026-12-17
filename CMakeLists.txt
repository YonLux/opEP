cmake_minimum_required(VERSION 3.20)

# 路径用正斜杠；含空格必须加引号
set(ONNXRUNTIME_ROOT "C:/Users/V88/Desktop/onnxruntime-win-x64-gpu_cuda12-1.32.0")
set(CUDAToolkit_ROOT  "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6")
set(CMAKE_CUDA_COMPILER "${CUDAToolkit_ROOT}/bin/nvcc.exe")
set(CMAKE_CUDA_ARCHITECTURES 89)   # 按你的显卡改：86=RTX30系, 89=RTX40系(4060 Ti)

project(my_app LANGUAGES CXX CUDA)

# ORT 的 C++ 头文件需要 C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 源码是 UTF-8,避免 MSVC 按 GBK(936) 解析报 C4819
# 注意:/utf-8 只能给 cl,nvcc 会把它当成输入文件;CUDA 要用 -Xcompiler 转发
if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
endif()

# 关键：提供 CUDA::cudart 等 imported target
find_package(CUDAToolkit REQUIRED)

add_executable(my_app
    main.cc
    my_relu_kernel.cu          # .cu 必须列进来
    # my_ep.cc my_relu_cuda_kernel.cc my_relu_op.cc 按需加
    # 这里main.cc → main.obj（cl.exe），my_relu_kernel.cu → my_relu_kernel.cu.obj   生成链接命令：把这些 obj 全部传给链接器  这样C++和cu中的代码就可以连接了。
)

target_include_directories(my_app PRIVATE
    "${ONNXRUNTIME_ROOT}/include"
)

target_link_libraries(my_app PRIVATE
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib"
    CUDA::cudart
)

# 把运行时 DLL 拷到 exe 旁边，省得配 PATH
# CUDA EP 需要 onnxruntime_providers_cuda.dll + onnxruntime_providers_shared.dll
foreach(_dll
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll"
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime_providers_cuda.dll"
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime_providers_shared.dll")
    add_custom_command(TARGET my_app POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${_dll}" $<TARGET_FILE_DIR:my_app>
    )
endforeach()

# ORT 1.32 的 CUDA EP 需要 CUDA 12.8+ 的 cudart(cudaLibrary* API),
# 本机 toolkit 是 12.6,用 deps 里从 pip wheel 提取的 12.9 cudart 覆盖
# (exe 目录的 DLL 搜索优先级高于 PATH)
add_custom_command(TARGET my_app POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/deps/cudart64_12.dll"
        $<TARGET_FILE_DIR:my_app>
)

# 模型也拷到 exe 旁边（main.cc 用相对路径加载）
add_custom_command(TARGET my_app POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/model_with_myrelu.onnx"
        $<TARGET_FILE_DIR:my_app>
)