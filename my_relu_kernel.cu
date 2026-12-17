// my_relu_kernel.cu

// 有时候还是要自信一点 你干的活有时候一般的实习公司也干不了啊。除了公司设置的研究所
// 冰冻三尺非一日之寒
#include <cuda_runtime.h>

__global__ void my_relu_kernel(const float* __restrict__ x,
                               float* __restrict__ y,
                               int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr float kLeakSlope = 0.001f;  
    if (idx < count) {
        float v = x[idx];
        // this is your relu : we give it a name: eerelue
        // 写代码的时候要注意数值稳定性
        y[idx] = v > 0.f  ? v : 0;
        // 1.6652 3.8115 -15.0871 14.3868
        //y[idx] = v > 0.f ? v + __logf(1+__expf(- v)) : kLeakSlope*v; 
        //0.9774 3.6757 -15.3386 14.6683
    }
}

// host 侧启动函数（在 .cu 里暴露给 .cc 调用）   这是一个启动函数  使用cpu启动gpu
void launch_my_relu(const float* x, float* y, int count, cudaStream_t stream) {
    if (count <= 0) return;
    const int threads = 256;
    const int blocks  = (count + threads - 1) / threads;
    my_relu_kernel<<<blocks, threads, 0, stream>>>(x, y, count); //这是普通的 1D Grid 启动
}