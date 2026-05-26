"""Export trained model to ONNX format with optional INT8 quantization."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model.network import SignLanguageModel


def export_onnx(model_path: str, output_path: str = "checkpoints/model.onnx",
                quantize: bool = False, opset: int = 17):
    """Export PyTorch model to ONNX."""
    print(f"[INFO] Loading model from {model_path}")

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    model_config = checkpoint.get("model_config", {})

    model = SignLanguageModel(
        num_classes=model_config.get("num_classes", 330),
        d_model=model_config.get("d_model", 256),
        nhead=model_config.get("nhead", 8),
        num_encoder_layers=model_config.get("num_encoder_layers", 4),
        dim_feedforward=model_config.get("dim_feedforward", 512),
        dropout=0.0,  # No dropout for inference
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Dummy input
    dummy_input = torch.randn(1, 1, 15, 21, 3)

    # Export
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Exporting to ONNX (opset={opset})...")
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        opset_version=opset,
        input_names=["landmarks"],
        output_names=["logits"],
        dynamic_axes={
            "landmarks": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )
    print(f"[INFO] ONNX model saved to {output_path}")

    # Verify
    try:
        import onnx
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)
        print("[INFO] ONNX model verification passed")
    except Exception as e:
        print(f"[WARN] ONNX verification failed: {e}")

    # Quantize
    if quantize:
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
            quantized_path = output_path.with_suffix(".quant.onnx")
            print(f"[INFO] Quantizing model to INT8...")
            quantize_dynamic(
                str(output_path),
                str(quantized_path),
                weight_type=QuantType.QUInt8,
            )
            print(f"[INFO] Quantized model saved to {quantized_path}")

            # Size comparison
            orig_size = output_path.stat().st_size / 1024 / 1024
            quant_size = quantized_path.stat().st_size / 1024 / 1024
            print(f"[INFO] Size: {orig_size:.1f}MB -> {quant_size:.1f}MB ({quant_size/orig_size*100:.1f}%)")
        except Exception as e:
            print(f"[WARN] Quantization failed: {e}")

    # Benchmark inference speed
    try:
        import onnxruntime as ort
        print("\n[BENCHMARK] ONNX Runtime inference speed:")
        sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
        input_data = np.random.randn(1, 1, 15, 21, 3).astype(np.float32)

        # Warmup
        for _ in range(10):
            sess.run(None, {"landmarks": input_data})

        # Benchmark
        import time
        times = []
        for _ in range(100):
            t0 = time.perf_counter()
            sess.run(None, {"landmarks": input_data})
            times.append((time.perf_counter() - t0) * 1000)

        print(f"  Mean: {np.mean(times):.2f}ms")
        print(f"  Std:  {np.std(times):.2f}ms")
        print(f"  Min:  {np.min(times):.2f}ms")
        print(f"  Max:  {np.max(times):.2f}ms")
        print(f"  FPS:  {1000/np.mean(times):.1f}")

        if quantize and quantized_path.exists():
            print("\n[BENCHMARK] Quantized model:")
            sess_q = ort.InferenceSession(str(quantized_path), providers=["CPUExecutionProvider"])
            times_q = []
            for _ in range(100):
                t0 = time.perf_counter()
                sess_q.run(None, {"landmarks": input_data})
                times_q.append((time.perf_counter() - t0) * 1000)
            print(f"  Mean: {np.mean(times_q):.2f}ms")
            print(f"  FPS:  {1000/np.mean(times_q):.1f}")
    except Exception as e:
        print(f"[WARN] Benchmark failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument("--model", type=str, default="checkpoints/best_model.pth",
                        help="Path to PyTorch model checkpoint")
    parser.add_argument("--output", type=str, default="checkpoints/model.onnx",
                        help="Output ONNX model path")
    parser.add_argument("--quantize", action="store_true",
                        help="Enable INT8 quantization")
    parser.add_argument("--opset", type=int, default=17,
                        help="ONNX opset version")
    args = parser.parse_args()

    export_onnx(args.model, args.output, args.quantize, args.opset)


if __name__ == "__main__":
    main()
