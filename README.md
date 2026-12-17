my_relu_kernel.cu	计算本身：kernel + launch_my_relu	GPU
my_relu_op.h	适配层：把 launch_my_relu 包装成 ONNX Runtime 认识的「自定义算子」	CPU（调用方）
main.cc	驱动程序：创建 session、注册算子、加载模型、跑推理	CPU（主程序）

就读于浙大的大佬也是自学找方向
---

main.cc 注册用





v88 new/operator/mlpbyonnx/EP 中

验证结果：
./my_app.exe
Y (4 values): 1.6652 3.8115 -15.0871 14.3868     ← MyRelu 跑在 GPU
CPU reference: 1.6652191 3.8114598 -15.087059 14.386823   ← 完全一致
复现命令：
cd operator/test/mlpbyonnx/EP  // 一定要在cmakelists 同文件目录下编译
python make_model.py
cmake -S . -B build -G "Visual Studio 17 2022" -A x64   // 生成项目框架
cmake --build build --config Release  //按发布版Release来编译
cd build/Release && ./my_app.exe