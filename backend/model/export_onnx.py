#!/usr/bin/env python3
"""
ONNX Export Script for Movie Sentiment Model

Exports trained DistilBERT model to ONNX format for optimized inference.
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Optional

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

# Add backend to path
sys.path.append(str(Path(__file__).parent.parent))

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
DEFAULT_MODEL_PATH = ARTIFACTS_DIR / "distilbert_latest"
ONNX_MODEL_PATH = ARTIFACTS_DIR / "distilbert_model.onnx"
QUANTIZED_MODEL_PATH = ARTIFACTS_DIR / "distilbert_model_quantized.onnx"
MAX_LENGTH = 256


def export_to_onnx(
    model_path: str,
    output_path: str,
    max_length: int = MAX_LENGTH,
    quantize: bool = False
) -> bool:
    """
    Export PyTorch model to ONNX format.
    
    Args:
        model_path: Path to the trained model directory
        output_path: Path for the ONNX model
        max_length: Maximum sequence length
        quantize: Whether to quantize the model
        
    Returns:
        True if successful, False otherwise
    """
    try:
        logger.info(f"Loading model from: {model_path}")
        
        # Load tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        
        # Set model to evaluation mode
        model.eval()
        
        # Create dummy input
        dummy_text = "This is a sample movie review for ONNX export."
        dummy_inputs = tokenizer(
            dummy_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        )
        
        # Export to ONNX
        logger.info("Exporting model to ONNX...")
        torch.onnx.export(
            model,
            (dummy_inputs["input_ids"], dummy_inputs["attention_mask"]),
            output_path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "logits": {0: "batch_size"}
            }
        )
        
        # Verify ONNX model
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        logger.info("ONNX model verification successful")
        
        # Quantize if requested
        if quantize:
            quantized_path = output_path.replace(".onnx", "_quantized.onnx")
            logger.info("Quantizing ONNX model...")
            quantize_dynamic(
                output_path,
                quantized_path,
                weight_type=QuantType.QUInt8
            )
            logger.info(f"Quantized model saved to: {quantized_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"ONNX export failed: {e}")
        return False


def test_onnx_model(model_path: str, tokenizer_path: str) -> bool:
    """
    Test ONNX model with sample inputs.
    
    Args:
        model_path: Path to the ONNX model
        tokenizer_path: Path to the tokenizer
        
    Returns:
        True if test successful, False otherwise
    """
    try:
        logger.info("Testing ONNX model...")
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        
        # Load ONNX model
        ort_session = ort.InferenceSession(model_path)
        
        # Test with sample texts
        test_texts = [
            "This movie was absolutely amazing! I loved every minute of it.",
            "Terrible acting and a boring plot. Waste of time.",
            "The cinematography was beautiful but the story was confusing."
        ]
        
        for text in test_texts:
            # Tokenize input
            inputs = tokenizer(
                text,
                return_tensors="np",
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH
            )
            
            # Run inference
            outputs = ort_session.run(
                None,
                {
                    "input_ids": inputs["input_ids"],
                    "attention_mask": inputs["attention_mask"]
                }
            )
            
            # Get predictions
            logits = outputs[0]
            predictions = np.argmax(logits, axis=1)
            probabilities = torch.softmax(torch.tensor(logits), dim=1).numpy()
            
            logger.info(f"Text: {text}")
            logger.info(f"Prediction: {'Positive' if predictions[0] == 1 else 'Negative'}")
            logger.info(f"Confidence: {probabilities[0][predictions[0]]:.4f}")
        
        logger.info("ONNX model test successful")
        return True
        
    except Exception as e:
        logger.error(f"ONNX model test failed: {e}")
        return False


def create_onnx_inference_script(output_dir: str):
    """
    Create a Python script for ONNX model inference.
    
    Args:
        output_dir: Directory to save the inference script
    """
    script_content = '''#!/usr/bin/env python3
"""
ONNX Model Inference Script for Movie Sentiment Analysis
"""

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

class ONNXSentimentPredictor:
    """ONNX-based sentiment predictor."""
    
    def __init__(self, model_path: str, tokenizer_path: str, max_length: int = 256):
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.max_length = max_length
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        
        # Load ONNX model
        self.session = ort.InferenceSession(model_path)
        
        logger.info(f"ONNX model loaded from: {model_path}")
    
    def predict(self, text: str) -> Dict[str, Any]:
        """
        Predict sentiment for a single text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with prediction results
        """
        # Tokenize input
        inputs = self.tokenizer(
            text,
            return_tensors="np",
            padding=True,
            truncation=True,
            max_length=self.max_length
        )
        
        # Run inference
        outputs = self.session.run(
            None,
            {
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"]
            }
        )
        
        # Process outputs
        logits = outputs[0]
        probabilities = torch.softmax(torch.tensor(logits), dim=1).numpy()[0]
        prediction = np.argmax(probabilities)
        confidence = float(probabilities[prediction])
        
        return {
            "label": "pos" if prediction == 1 else "neg",
            "confidence": confidence,
            "model": "onnx_distilbert",
            "probabilities": {
                "negative": float(probabilities[0]),
                "positive": float(probabilities[1])
            }
        }
    
    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Predict sentiment for multiple texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        for text in texts:
            try:
                result = self.predict(text)
                results.append(result)
            except Exception as e:
                logger.error(f"Error predicting text: {e}")
                results.append({
                    "label": "error",
                    "confidence": 0.0,
                    "model": "onnx_distilbert",
                    "error": str(e)
                })
        
        return results

# Example usage
if __name__ == "__main__":
    import torch
    
    # Initialize predictor
    predictor = ONNXSentimentPredictor(
        model_path="distilbert_model.onnx",
        tokenizer_path="."
    )
    
    # Test predictions
    test_texts = [
        "This movie was absolutely amazing!",
        "Terrible acting and boring plot.",
        "The cinematography was beautiful but confusing story."
    ]
    
    for text in test_texts:
        result = predictor.predict(text)
        print(f"Text: {text}")
        print(f"Prediction: {result['label']} (confidence: {result['confidence']:.4f})")
        print()
'''
    
    script_path = Path(output_dir) / "onnx_inference.py"
    with open(script_path, "w") as f:
        f.write(script_content)
    
    logger.info(f"Inference script saved to: {script_path}")


def main():
    """Main export function."""
    parser = argparse.ArgumentParser(description="Export DistilBERT model to ONNX")
    parser.add_argument("--model-path", type=str, default=str(DEFAULT_MODEL_PATH),
                       help="Path to the trained model directory")
    parser.add_argument("--output-path", type=str, default=str(ONNX_MODEL_PATH),
                       help="Path for the ONNX model")
    parser.add_argument("--quantize", action="store_true", default=True,
                       help="Quantize the ONNX model")
    parser.add_argument("--test", action="store_true", default=True,
                       help="Test the exported ONNX model")
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH,
                       help="Maximum sequence length")
    
    args = parser.parse_args()
    
    logger.info("Starting ONNX export...")
    logger.info(f"Model path: {args.model_path}")
    logger.info(f"Output path: {args.output_path}")
    logger.info(f"Quantize: {args.quantize}")
    
    # Check if model exists
    if not Path(args.model_path).exists():
        logger.error(f"Model path does not exist: {args.model_path}")
        return
    
    # Export to ONNX
    success = export_to_onnx(
        model_path=args.model_path,
        output_path=args.output_path,
        max_length=args.max_length,
        quantize=args.quantize
    )
    
    if not success:
        logger.error("ONNX export failed")
        return
    
    # Test model if requested
    if args.test:
        test_success = test_onnx_model(args.output_path, args.model_path)
        if not test_success:
            logger.warning("ONNX model test failed")
    
    # Create inference script
    create_onnx_inference_script(Path(args.output_path).parent)
    
    logger.info("ONNX export completed successfully!")


if __name__ == "__main__":
    main()
