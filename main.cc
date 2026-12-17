// main.cc
#include "onnxruntime_cxx_api.h"
#include "my_relu_op.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

int main() {
    //初始化一个env 主要作用是设定全局日志的过滤级别和来源标识。
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "MyEPDemo");

    // 0. 创建与 CUDA EP 共享的 stream:
    // EP 的 kernel 和 MyRelu 在同一条 stream 上执行,顺序由 CUDA 保证

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    //stream 可以理解为 GPU 上的一个命令队列/执行队列：主机端把 kernel 启动、异步拷贝、事件等操作按顺序提交到这个队列 PU 再异步执行。
    {
        // 1. 注册自定义算子 domain
        MyReluOp my_relu_op(stream);
        Ort::CustomOpDomain domain("my.domain");
        domain.Add(&my_relu_op);  //domain 就是一个算子容器

        // 2. SessionOptions:加 custom op domain + CUDA EP
        Ort::SessionOptions so;  //创建了一个 ONNX Runtime 会话配置对象
        so.Add(domain);   // 方法名是 Add,不是 AddCustomOpDomain
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        // so.Add(domain); 这一行里的 domain，本质上是一个 Ort::CustomOpDomain 对象。
        //它代表一个自定义算子域（Custom Operator Domain），是 ONNX Runtime 用来组织和注册自定义算子的一组命名空间。


        OrtCUDAProviderOptions cuda_opts;  // 创建 CUDA EP 的配置结构体
        cuda_opts.device_id = 0;  // 指定使用 0 号 GPU
        cuda_opts.has_user_compute_stream = 1;  //  声明“我将提供一个自定义计算流”
        cuda_opts.user_compute_stream = stream;   // 让 CUDA EP 用我们创建的 stream
        so.AppendExecutionProvider_CUDA(cuda_opts); //配置好的cuda选项 注册到会话选项so中
        // CPU EP 是默认兜底,不用显式注册:
        // MyRelu → CUDA EP(GPU),其余节点 → CPU EP,
        // 边界自动插入 MemcpyToHost / MemcpyFromHost

        // 3. 加载模型。Windows 上 ORTCHAR_T 是 wchar_t,必须用宽字符串
        // 创建一个 Session时发生   这里的内置算子在session中
        Ort::Session session(env, L"model_with_myrelu.onnx", so);  

        // 4. 跑一次推理验证: X[2,6] → Y[2,2]
        //“数据”和“模型里的输入/输出槽位”对应起来
        Ort::AllocatorWithDefaultOptions allocator;
        auto input_name = session.GetInputNameAllocated(0, allocator);
        auto output_name = session.GetOutputNameAllocated(0, allocator);

        std::vector<float> x = {   // 在c++中数组的表示 {}
            -3.f, -2.f, -1.f, 0.f, 1.f, 2.f,
             3.f,  2.f,  1.f, 0.f, -1.f, -2.f,
        };
        std::vector<int64_t> input_shape = {2, 6};
        Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault); //只是告诉 ONNX Runtime：接下来创建张量时，数据应该放在CPU 内存（Host 内存）里，使用 Arena 分配器，内存类型为默认。
        // 把数据包装为张量的形式 为后续的输入准备
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            mem_info, x.data(), x.size(), input_shape.data(), input_shape.size());

        const char* inputs[] = {input_name.get()};
        const char* outputs[] = {output_name.get()};
        auto results = session.Run(Ort::RunOptions{nullptr},
                                   inputs, &input_tensor, 1,
                                   outputs, 1);
        //
        const float* y = results[0].GetTensorData<float>();
        size_t n = results[0].GetTensorTypeAndShapeInfo().GetElementCount();
        std::printf("Y (%zu values):", n);
        for (size_t i = 0; i < n; ++i) std::printf(" %.4f", y[i]);
        std::printf("\n");
    }   // session 先析构,再销毁 stream

    cudaStreamDestroy(stream);
    return 0;
}