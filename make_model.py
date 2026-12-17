# make_model.py  把 mlp_handmade.onnx 里的 Relu 替换成 my.domain::MyRelu
import onnx

m = onnx.load("../mlp_handmade.onnx")
for node in m.graph.node:
    if node.op_type == "Relu":
        node.domain = "my.domain"
        node.op_type = "MyRelu"

# 声明自定义 domain 的 opset 版本
m.opset_import.append(onnx.helper.make_opsetid("my.domain", 1))
onnx.save(m, "model_with_myrelu.onnx")
print("saved model_with_myrelu.onnx")