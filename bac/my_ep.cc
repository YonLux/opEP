// my_ep.cc
#include "onnxruntime_cxx_api.h"
#include "onnxruntime_c_api.h"
#include <cuda_runtime.h>

// ---- 一个最简 CUDA allocator ----
struct MyCudaAllocator : OrtAllocator {
    void* Alloc(size_t size) override {
        void* p = nullptr;
        cudaMalloc(&p, size);
        return p;
    }
    void Free(void* p) override { cudaFree(p); }
    const OrtMemoryInfo* Info() const override { return info_; }
    void* Reserve(size_t size) override { return Alloc(size); }  // 简化
    OrtAllocator* info_;   // 指向注册时的 OrtMemoryInfo
};

class MyEp : public OrtEp {
public:
    MyEp() {
        cudaStreamCreate(&stream_);

        // 声明 allocator 的 device 是 GPU
        OrtMemoryInfo* mem_info = nullptr;
        OrtApi::Get().CreateMemoryInfo(
            "MyEP_CUDA", OrtDeviceAllocator,
            0, OrtMemTypeDefault,
            OrtDevice(OrtDevice::GPU, OrtDevice::MemType::DEFAULT, 0),
            &mem_info);
        allocator_.info_ = mem_info;
    }

    ~MyEp() override {
        cudaStreamDestroy(stream_);
    }

    // ---------- 1. 认领节点 ----------
    std::vector<std::unique_ptr<ComputeCapability>>
    GetCapability(const GraphViewer& graph,
                  const std::vector<const OrtNode*>&,
                  const ImplicitInputDefs&,
                  const LayoutQueryFn&,
                  const OrtDevice&) const override {
        std::vector<std::unique_ptr<ComputeCapability>> result;
        std::vector<NodeIndex> supported;

        for (const auto& node : graph.Nodes()) {
            if (node.Domain() == "my.domain" && node.OpType() == "MyRelu") {
                supported.push_back(node.Index());
            }
        }
        if (!supported.empty()) {
            auto subgraph = std::make_unique<GraphViewer>(graph);
            subgraph->SetNodes(supported);
            result.push_back(std::make_unique<ComputeCapability>(
                std::move(subgraph), "MyEP"));
        }
        return result;
    }

    // ---------- 2. 编译子图 ----------
    Status Compile(const std::vector<ComputeCapability>& capabilities,
                   const std::vector<const OrtNode*>&,
                   const std::vector<const OrtValue*>&,
                   const std::vector<const OrtNode*>&,
                   const std::vector<const OrtValue*>&,
                   ...) override {
        // 为每个被认领的节点创建 kernel 实例，并把 stream 传进去
        for (const auto& cap : capabilities) {
            for (auto idx : cap->sub_graph->GetNodes()) {
                // 创建 MyReluCudaKernel，传入本 EP 的 stream
                kernels_[idx] = std::make_unique<MyReluCudaKernel>(nullptr, stream_);
            }
        }
        return Status::OK();
    }

    // ---------- 3. 执行 ----------
    Status Execute(const std::vector<const OrtValue*>& inputs,
                   std::vector<OrtValue>& outputs,
                   ...) override {
        // 最小实现：按子图顺序逐个调用 kernel
        // 生产实现要按拓扑序调度、处理多输入多输出、管理 stream 依赖
        return Status::OK();
    }

    // ---------- 暴露 allocator 给 ORT ----------
    const OrtAllocator* GetAllocator() const override { return &allocator_; }

private:
    cudaStream_t stream_;
    mutable MyCudaAllocator allocator_;
    std::unordered_map<NodeIndex, std::unique_ptr<MyReluCudaKernel>> kernels_;
};