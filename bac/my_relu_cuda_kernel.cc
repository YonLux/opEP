// my_relu_cuda_kernel.cc
#include "onnxruntime_cxx_api.h"
#include "onnxruntime_c_api.h"
#include <cuda_runtime.h>

// 声明 .cu 里的启动函数
void launch_my_relu(const float* x, float* y, int count, cudaStream_t stream);

class MyReluCudaKernel : public OrtKernel {
public:
    // 构造函数里可以拿 EP 传进来的 stream（见第 4 节）
    MyReluCudaKernel(const OrtKernelInfo* /*info*/, cudaStream_t stream)
        : stream_(stream) {}

    void Compute(OrtKernelContext* context) override {
        // ---- 1. 拿输入 ----
        const OrtValue* input_ort = OrtKernelContext_GetInput(context, 0);
        Ort::ConstValue input(input_ort);

        auto info  = input.GetTensorTypeAndShapeInfo();
        auto shape = info.GetShape();             // std::vector<int64_t>
        int64_t count = info.GetElementCount();

        // ⚠️ 关键：这里的指针是 device 指针，
        //    因为 MyEP 的 allocator 分配的是 GPU 显存
        const float* x = input.GetTensorData<float>();

        // ---- 2. 分配输出 ----
        // OrtKernelContext_GetOutput 会走 MyEP 注册的 allocator → 得到 device 内存
        Ort::UnownedValue output =
            OrtKernelContext_GetOutputAsValue(context, 0,
                                              shape.data(), shape.size());
        float* y = output.GetTensorMutableData<float>();

        // ---- 3. 启动 CUDA kernel ----
        launch_my_relu(x, y, static_cast<int>(count), stream_);

        // ---- 4. 同步 ----
        // 方式 A：整卡同步（最简单，但慢）
        // cudaDeviceSynchronize();

        // 方式 B：只同步本 stream（推荐）
        if (stream_ != nullptr) {
            cudaStreamSynchronize(stream_);
        } else {
            cudaDeviceSynchronize();   // 默认流
        }

        // ⚠️ ORT 不负责替你的自定义 kernel 做 stream 同步，
        //    如果不在这里同步，后续 CPU 读取结果时会拿到未完成的数据。
    }

private:
    cudaStream_t stream_;
};