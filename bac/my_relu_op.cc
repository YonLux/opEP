// my_relu_op.cc   注册custom opd 的schema
#include "onnxruntime_cxx_api.h"

const char* kMyDomain = "my.domain";

// 算子 schema：domain = my.domain，op = MyRelu
ONNX_OPERATOR_SCHEMA_EX("MyRelu",
                        kMyDomain,
                        kMyDomain,
                        1,
                        false,
                        "My custom Relu on CUDA")
    .SinceVersion(1)
    .Input(0, "X", "input", "T")
    .Output(0, "Y", "output", "T")
    .TypeConstraint("T", {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT}, "float only");