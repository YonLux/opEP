import onnxruntime as ort

print("version:", ort.__version__)
print("file   :", ort.__file__)
print("providers:", ort.get_available_providers())

# 实际创建 session 测试
sess = ort.InferenceSession("mlp_handmade.onnx", providers=["CPUExecutionProvider"])
print("session providers:", sess.get_providers())



# C:\Users\V88\Desktop\onnxruntime-win-x64-gpu_cuda12-1.32.0