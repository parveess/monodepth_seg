import torch
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
from monodepth_seg.models.loaders import load_midas, load_deeplabv3

def export_to_onnx(model, dummy_input, filename):
    """Export a PyTorch model to ONNX format."""
    torch.onnx.export(
        model,
        dummy_input,
        filename,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size', 2: 'height', 3: 'width'},
                      'output': {0: 'batch_size', 2: 'height', 3: 'width'}}
    )
    print(f"Exported {filename}")

def quantize_model(onnx_path, quantized_path):
    """Apply dynamic quantization to an ONNX model."""
    quantize_dynamic(
        onnx_path,
        quantized_path,
        weight_type=QuantType.QUInt8
    )
    print(f"Quantized {quantized_path}")

if __name__ == "__main__":
    # 1. MiDaS
    midas, _ = load_midas()
    dummy_midas = torch.randn(1, 3, 384, 384)
    export_to_onnx(midas, dummy_midas, "midas_large.onnx")
    quantize_model("midas_large.onnx", "midas_large_quant.onnx")
    
    # 2. DeepLabV3
    seg, _ = load_deeplabv3()
    dummy_seg = torch.randn(1, 3, 520, 520)
    # Special export for DeepLabV3 which returns a dict
    torch.onnx.export(
        seg,
        dummy_seg,
        "deeplabv3.onnx",
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size', 2: 'height', 3: 'width'}}
    )
    quantize_model("deeplabv3.onnx", "deeplabv3_quant.onnx")
