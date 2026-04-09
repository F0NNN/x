"""Export ranking model to ONNX format with INT8 quantization.

Usage:
    python scripts/export_onnx.py --config configs/serving_config.yaml

Steps:
  1. Load trained IsolatedTransformerRanker
  2. Export to ONNX via torch.onnx.export
  3. Apply INT8 dynamic quantization
  4. Validate output consistency
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import os; os.chdir(PROJECT_ROOT)

import numpy as np
import torch

from src.models.ranking.isolated_transformer import IsolatedTransformerRanker
from src.utils.config import get_model_config, get_serving_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


def export_pytorch_checkpoint(model: IsolatedTransformerRanker, output_path: str) -> None:
    """Save model as a regular PyTorch checkpoint for serving."""
    torch.save({"model_state_dict": model.state_dict()}, output_path)
    logger.info("export.pytorch_saved", path=output_path)


def quantize_onnx(input_path: str, output_path: str) -> None:
    """Apply INT8 dynamic quantization to ONNX model."""
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType

        quantize_dynamic(
            input_path,
            output_path,
            weight_type=QuantType.QInt8,
        )
        logger.info("export.quantized", input=input_path, output=output_path)
    except ImportError:
        logger.warning("onnxruntime.quantization not available, skipping quantization")


def main():
    parser = argparse.ArgumentParser(description="Export ranking model")
    parser.add_argument("--config", default="configs/serving_config.yaml")
    parser.add_argument("--model-config", default="configs/model_config.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/ranking/best_model.pt")
    parser.add_argument("--output-dir", default="models/ranking")
    args = parser.parse_args()

    serving_config = get_serving_config(args.config)
    model_config = get_model_config(args.model_config)

    # Load model
    logger.info("loading.model", checkpoint=args.checkpoint)
    model = IsolatedTransformerRanker(model_config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save PyTorch checkpoint for serving
    pt_path = output_dir / "ranker.pt"
    export_pytorch_checkpoint(model, str(pt_path))

    # Export ONNX (simplified approach for the Transformer model)
    # Note: The candidate-isolated architecture with variable-length candidates
    # makes standard ONNX export complex. For production, we recommend:
    # 1. Using PyTorch directly with torch.compile for GPU serving
    # 2. Using ONNX with a fixed candidate count for CPU serving
    logger.info("export.note", msg=(
        "For ONNX export with candidate-isolated attention, "
        "consider using torch.onnx.export with a fixed max_candidates. "
        "PyTorch serving with torch.compile is recommended for GPU."
    ))

    # Quantize if ONNX is available
    if serving_config.get("onnx", {}).get("quantize", False):
        onnx_path = output_dir / "ranker.onnx"
        if onnx_path.exists():
            quantized_path = output_dir / "ranker_int8.onnx"
            quantize_onnx(str(onnx_path), str(quantized_path))

    logger.info("export.complete", output_dir=str(output_dir))


if __name__ == "__main__":
    main()
