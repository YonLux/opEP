// my_relu_op.h
// 把 MyRelu 注册为 OrtCustomOp,挂到 CUDA EP 上。
// 输入/输出都是 GPU device 指针;kernel 与 CUDA EP 共用同一条 stream。
#pragma once
#include "onnxruntime_cxx_api.h"
#include <cuda_runtime.h>
#include <climits>
#include <vector>

// 在 my_relu_kernel.cu 里实现
void launch_my_relu(const float* x, float* y, int count, cudaStream_t stream);
// 1. 声明是自足的，只要参数类型已知
/*
.obj 是编译后、链接前的产物
链接：链接器拿着 main.obj 里的未解析引用，去各个目标文件里找同名符号，
在 my_relu_kernel.cu.obj 里找到，绑定。两边对上的媒介是符号名，不是头文件。
*/


// 以下为什么要一直用struct
//oogle C++ 风格指南里 struct 用于「被动数据载体」，class 用于「有行为且有不变量的对象」。

// ---- kernel:每次 Compute 被 ORT 调用 ----
struct MyReluKernel {
    //  自己定义了一个接受一个参数的构造函数  让结构体也能接受参数
    explicit MyReluKernel(cudaStream_t stream) : stream_(stream) {} 

    void Compute(OrtKernelContext* context) {//OrtKernelContext* context拿到该设备
        const OrtApi& api = Ort::GetApi();

        // 1. 拿输入。因为 op 注册在 CUDA EP,这里拿到的是 device 指针
        const OrtValue* input = nullptr;
        Ort::ThrowOnError(api.KernelContext_GetInput(context, 0, &input));  // 错误检查  就是已检查是在检查调用是否成功
        OrtTensorTypeAndShapeInfo* shape_info = nullptr;
        Ort::ThrowOnError(api.GetTensorTypeAndShape(input, &shape_info));
        //count：张量的元素总数（各维乘积）     ndims：张量的维度数（rank）
        size_t count = 0;
        Ort::ThrowOnError(api.GetTensorShapeElementCount(shape_info, &count));
        size_t ndims = 0;
        Ort::ThrowOnError(api.GetDimensionsCount(shape_info, &ndims));
        std::vector<int64_t> dims(ndims);
        if (ndims > 0) {
            Ort::ThrowOnError(api.GetDimensions(shape_info, dims.data(), ndims));  // 检查读取是否成功
        }
        api.ReleaseTensorTypeAndShapeInfo(shape_info);  //释放所有权

        // 2. 分配输出:走 CUDA EP 的 allocator → device 内存
        OrtValue* output = nullptr;
        Ort::ThrowOnError(api.KernelContext_GetOutput(
            context, 0, dims.data(), ndims, &output));  // 自定义算子内核向ort申请第零个张量 内核随后只需往这个输出里写数据。

        // 这里内存的关键   解包给gpu用 
        //ConstValue + GetTensorData：只读输入指针
        //UnownedValue + GetTensorMutableData：可写输出指针
        const float* x = Ort::ConstValue(input).GetTensorData<float>();
        float* y = Ort::UnownedValue(output).GetTensorMutableData<float>();

        // 3. 在与 CUDA EP 相同的 stream 上启动 → 与前后节点天然保序
        launch_my_relu(x, y, static_cast<int>(count), stream_);

        // 4. 共用 stream 时理论上不需要同步;这里保留,演示更直观
        cudaStreamSynchronize(stream_);
    }

    cudaStream_t stream_;
};

// ---- op schema + kernel 工厂:填 OrtCustomOp 函数指针表 ----
struct MyReluOp : OrtCustomOp {
    explicit MyReluOp(cudaStream_t stream) : OrtCustomOp{}, stream_(stream) {
        //下面在配置OrtCustomOp  
        OrtCustomOp::version = ORT_API_VERSION;
        OrtCustomOp::CreateKernel =
            [](const OrtCustomOp* op, const OrtApi*, const OrtKernelInfo*) -> void* {
                return new MyReluKernel(static_cast<const MyReluOp*>(op)->stream_);
            };
        OrtCustomOp::GetName = [](const OrtCustomOp*) { return "MyRelu"; };
        // 关键:返回 CUDA EP 的名字,MyRelu 就会被 CUDA EP 认领
        OrtCustomOp::GetExecutionProviderType =
            [](const OrtCustomOp*) { return "CUDAExecutionProvider"; };
        OrtCustomOp::GetInputTypeCount = [](const OrtCustomOp*) -> size_t { return 1; };
        OrtCustomOp::GetOutputTypeCount = [](const OrtCustomOp*) -> size_t { return 1; };
        OrtCustomOp::GetInputType =
            [](const OrtCustomOp*, size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
        OrtCustomOp::GetOutputType =
            [](const OrtCustomOp*, size_t) { return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; };
        OrtCustomOp::KernelCompute = [](void* kernel, OrtKernelContext* ctx) {
            static_cast<MyReluKernel*>(kernel)->Compute(ctx);
        };
        OrtCustomOp::KernelDestroy = [](void* kernel) {
            delete static_cast<MyReluKernel*>(kernel);
        };

        // 下面这些回调在 ORT 1.32 里会被无条件调用,不能留 nullptr,
        // 否则 session 初始化时直接调用空指针崩溃(参考 onnxruntime_lite_custom_op.h)
        OrtCustomOp::GetInputMemoryType =
            [](const OrtCustomOp*, size_t) { return OrtMemTypeDefault; };
        OrtCustomOp::GetInputCharacteristic =
            [](const OrtCustomOp*, size_t) { return INPUT_OUTPUT_REQUIRED; };
        OrtCustomOp::GetOutputCharacteristic =
            [](const OrtCustomOp*, size_t) { return INPUT_OUTPUT_REQUIRED; };
        OrtCustomOp::GetVariadicInputMinArity = [](const OrtCustomOp*) { return 0; };
        OrtCustomOp::GetVariadicInputHomogeneity = [](const OrtCustomOp*) { return 0; };
        OrtCustomOp::GetVariadicOutputMinArity = [](const OrtCustomOp*) { return 0; };
        OrtCustomOp::GetVariadicOutputHomogeneity = [](const OrtCustomOp*) { return 0; };
        OrtCustomOp::GetStartVersion = [](const OrtCustomOp*) { return 1; };
        OrtCustomOp::GetEndVersion = [](const OrtCustomOp*) { return INT_MAX; };
        // GetMayInplace / GetAliasMap / InferOutputShapeFn / *V2 可以留 nullptr,ORT 有判空
    }

    cudaStream_t stream_; // 声明一个成员变量(句柄)  
    
    //cudaStream_t stream_; 是这个 MyReluOp 结构体的成员变量，作用是：把构造时传入的 CUDA stream 保存下来，供 CreateKernel 回调在创建内核时取用，最终传给 MyReluKernel。
    
};