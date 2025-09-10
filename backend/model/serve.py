#!/usr/bin/env python3
"""
High-Performance Model Serving for Movie Sentiment Analysis

Implements batched async inference with ONNX/TorchScript optimization.
Supports both CPU and GPU inference with caching and rate limiting.
"""

import os
import sys
import asyncio
import time
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass
from collections import defaultdict
import json

import numpy as np
import torch
import onnxruntime as ort
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import redis
from prometheus_client import Counter, Histogram, Gauge, start_http_server

# Add backend to path
sys.path.append(str(Path(__file__).parent.parent))

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Prometheus metrics
REQUEST_COUNT = Counter('sentiment_requests_total', 'Total sentiment analysis requests', ['model_type'])
REQUEST_DURATION = Histogram('sentiment_request_duration_seconds', 'Request duration', ['model_type'])
BATCH_SIZE_HIST = Histogram('sentiment_batch_size', 'Batch size distribution')
QUEUE_SIZE = Gauge('sentiment_queue_size', 'Current queue size')
MODEL_LOAD_TIME = Histogram('model_load_duration_seconds', 'Model loading time')

# Configuration
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
MAX_BATCH_SIZE = int(os.getenv('MAX_BATCH_SIZE', '32'))
BATCH_TIMEOUT = float(os.getenv('BATCH_TIMEOUT', '0.1'))  # seconds
MAX_QUEUE_SIZE = int(os.getenv('MAX_QUEUE_SIZE', '1000'))
CACHE_TTL = int(os.getenv('CACHE_TTL', '3600'))  # seconds
REDIS_URL = os.getenv('REDIS_URL', 'redis://localhost:6379/0')
DEVICE = os.getenv('DEVICE', 'cpu')  # 'cpu', 'cuda', 'auto'

@dataclass
class PredictionRequest:
    """Single prediction request."""
    text: str
    future: asyncio.Future
    timestamp: float
    request_id: str

@dataclass
class BatchResult:
    """Batch prediction result."""
    predictions: List[Dict[str, Any]]
    processing_time: float
    batch_size: int

class ModelCache:
    """Simple in-memory cache for model predictions."""
    
    def __init__(self, max_size: int = 10000, ttl: int = 3600):
        self.cache = {}
        self.max_size = max_size
        self.ttl = ttl
        self.access_times = {}
    
    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """Get cached prediction."""
        if key in self.cache:
            if time.time() - self.access_times[key] < self.ttl:
                return self.cache[key]
            else:
                del self.cache[key]
                del self.access_times[key]
        return None
    
    def set(self, key: str, value: Dict[str, Any]) -> None:
        """Cache prediction."""
        if len(self.cache) >= self.max_size:
            # Remove oldest entry
            oldest_key = min(self.access_times.keys(), key=lambda k: self.access_times[k])
            del self.cache[oldest_key]
            del self.access_times[oldest_key]
        
        self.cache[key] = value
        self.access_times[key] = time.time()

class ONNXModelServer:
    """ONNX-based model server with batching."""
    
    def __init__(self, model_path: str, tokenizer_path: str, device: str = 'cpu'):
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        self.device = device
        self.session = None
        self.tokenizer = None
        self.cache = ModelCache()
        self.load_model()
    
    def load_model(self):
        """Load ONNX model and tokenizer."""
        start_time = time.time()
        
        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path)
            
            # Configure ONNX Runtime
            providers = ['CPUExecutionProvider']
            if self.device == 'cuda' and ort.get_device() == 'GPU':
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            
            # Load ONNX model
            self.session = ort.InferenceSession(
                self.model_path,
                providers=providers
            )
            
            load_time = time.time() - start_time
            MODEL_LOAD_TIME.observe(load_time)
            logger.info(f"ONNX model loaded in {load_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Failed to load ONNX model: {e}")
            raise
    
    def predict_single(self, text: str) -> Dict[str, Any]:
        """Predict sentiment for a single text."""
        # Check cache
        cache_key = f"onnx:{hash(text)}"
        cached_result = self.cache.get(cache_key)
        if cached_result:
            return cached_result
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="np",
            padding=True,
            truncation=True,
            max_length=256
        )
        
        # Run inference
        start_time = time.time()
        outputs = self.session.run(
            None,
            {
                "input_ids": inputs["input_ids"],
                "attention_mask": inputs["attention_mask"]
            }
        )
        inference_time = time.time() - start_time
        
        # Process outputs
        logits = outputs[0]
        probabilities = torch.softmax(torch.tensor(logits), dim=1).numpy()[0]
        prediction = np.argmax(probabilities)
        confidence = float(probabilities[prediction])
        
        result = {
            "label": "pos" if prediction == 1 else "neg",
            "confidence": confidence,
            "model": "onnx_distilbert",
            "inference_time": inference_time,
            "probabilities": {
                "negative": float(probabilities[0]),
                "positive": float(probabilities[1])
            }
        }
        
        # Cache result
        self.cache.set(cache_key, result)
        
        return result
    
    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Predict sentiment for a batch of texts."""
        if not texts:
            return []
        
        # Check cache for each text
        results = []
        uncached_texts = []
        uncached_indices = []
        
        for i, text in enumerate(texts):
            cache_key = f"onnx:{hash(text)}"
            cached_result = self.cache.get(cache_key)
            if cached_result:
                results.append(cached_result)
            else:
                results.append(None)
                uncached_texts.append(text)
                uncached_indices.append(i)
        
        # Process uncached texts
        if uncached_texts:
            # Tokenize batch
            inputs = self.tokenizer(
                uncached_texts,
                return_tensors="np",
                padding=True,
                truncation=True,
                max_length=256
            )
            
            # Run batch inference
            start_time = time.time()
            outputs = self.session.run(
                None,
                {
                    "input_ids": inputs["input_ids"],
                    "attention_mask": inputs["attention_mask"]
                }
            )
            inference_time = time.time() - start_time
            
            # Process outputs
            logits = outputs[0]
            probabilities = torch.softmax(torch.tensor(logits), dim=1).numpy()
            predictions = np.argmax(probabilities, axis=1)
            confidences = probabilities[np.arange(len(predictions)), predictions]
            
            # Update results
            for i, (text, pred, conf, probs) in enumerate(zip(uncached_texts, predictions, confidences, probabilities)):
                idx = uncached_indices[i]
                result = {
                    "label": "pos" if pred == 1 else "neg",
                    "confidence": float(conf),
                    "model": "onnx_distilbert",
                    "inference_time": inference_time / len(uncached_texts),
                    "probabilities": {
                        "negative": float(probs[0]),
                        "positive": float(probs[1])
                    }
                }
                results[idx] = result
                
                # Cache result
                cache_key = f"onnx:{hash(text)}"
                self.cache.set(cache_key, result)
        
        return results

class PyTorchModelServer:
    """PyTorch-based model server with batching."""
    
    def __init__(self, model_path: str, device: str = 'cpu'):
        self.model_path = model_path
        self.device = device
        self.model = None
        self.tokenizer = None
        self.cache = ModelCache()
        self.load_model()
    
    def load_model(self):
        """Load PyTorch model and tokenizer."""
        start_time = time.time()
        
        try:
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
            
            # Move to device
            if self.device == 'cuda' and torch.cuda.is_available():
                self.model = self.model.cuda()
            
            self.model.eval()
            
            load_time = time.time() - start_time
            MODEL_LOAD_TIME.observe(load_time)
            logger.info(f"PyTorch model loaded in {load_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Failed to load PyTorch model: {e}")
            raise
    
    def predict_single(self, text: str) -> Dict[str, Any]:
        """Predict sentiment for a single text."""
        # Check cache
        cache_key = f"pytorch:{hash(text)}"
        cached_result = self.cache.get(cache_key)
        if cached_result:
            return cached_result
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256
        )
        
        # Move to device
        if self.device == 'cuda' and torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        # Run inference
        start_time = time.time()
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)
            prediction = torch.argmax(probabilities, dim=1)
            confidence = probabilities[0][prediction[0]]
        
        inference_time = time.time() - start_time
        
        result = {
            "label": "pos" if prediction[0] == 1 else "neg",
            "confidence": float(confidence),
            "model": "pytorch_distilbert",
            "inference_time": inference_time,
            "probabilities": {
                "negative": float(probabilities[0][0]),
                "positive": float(probabilities[0][1])
            }
        }
        
        # Cache result
        self.cache.set(cache_key, result)
        
        return result
    
    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Predict sentiment for a batch of texts."""
        if not texts:
            return []
        
        # Check cache for each text
        results = []
        uncached_texts = []
        uncached_indices = []
        
        for i, text in enumerate(texts):
            cache_key = f"pytorch:{hash(text)}"
            cached_result = self.cache.get(cache_key)
            if cached_result:
                results.append(cached_result)
            else:
                results.append(None)
                uncached_texts.append(text)
                uncached_indices.append(i)
        
        # Process uncached texts
        if uncached_texts:
            # Tokenize batch
            inputs = self.tokenizer(
                uncached_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256
            )
            
            # Move to device
            if self.device == 'cuda' and torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            # Run batch inference
            start_time = time.time()
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=1)
                predictions = torch.argmax(probabilities, dim=1)
                confidences = probabilities[torch.arange(len(predictions)), predictions]
            
            inference_time = time.time() - start_time
            
            # Update results
            for i, (text, pred, conf, probs) in enumerate(zip(uncached_texts, predictions, confidences, probabilities)):
                idx = uncached_indices[i]
                result = {
                    "label": "pos" if pred == 1 else "neg",
                    "confidence": float(conf),
                    "model": "pytorch_distilbert",
                    "inference_time": inference_time / len(uncached_texts),
                    "probabilities": {
                        "negative": float(probs[0]),
                        "positive": float(probs[1])
                    }
                }
                results[idx] = result
                
                # Cache result
                cache_key = f"pytorch:{hash(text)}"
                self.cache.set(cache_key, result)
        
        return results

class BatchedInferenceServer:
    """High-performance batched inference server."""
    
    def __init__(self, model_type: str = 'onnx', model_path: str = None, device: str = 'cpu'):
        self.model_type = model_type
        self.device = device
        self.queue = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
        self.running = False
        self.model = None
        
        # Initialize model
        if model_type == 'onnx':
            onnx_path = model_path or str(ARTIFACTS_DIR / "distilbert_model.onnx")
            tokenizer_path = model_path.replace('.onnx', '') if model_path else str(ARTIFACTS_DIR / "distilbert_latest")
            self.model = ONNXModelServer(onnx_path, tokenizer_path, device)
        elif model_type == 'pytorch':
            pytorch_path = model_path or str(ARTIFACTS_DIR / "distilbert_latest")
            self.model = PyTorchModelServer(pytorch_path, device)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        # Start background task
        self.task = asyncio.create_task(self._batch_processor())
    
    async def predict(self, text: str, request_id: str = None) -> Dict[str, Any]:
        """Predict sentiment for a single text."""
        if request_id is None:
            request_id = f"req_{int(time.time() * 1000)}"
        
        future = asyncio.Future()
        request = PredictionRequest(
            text=text,
            future=future,
            timestamp=time.time(),
            request_id=request_id
        )
        
        try:
            await asyncio.wait_for(self.queue.put(request), timeout=1.0)
            result = await future
            return result
        except asyncio.TimeoutError:
            raise RuntimeError("Queue is full, please try again later")
    
    async def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Predict sentiment for multiple texts."""
        if not texts:
            return []
        
        # Process batch directly for better performance
        start_time = time.time()
        results = self.model.predict_batch(texts)
        processing_time = time.time() - start_time
        
        # Update metrics
        BATCH_SIZE_HIST.observe(len(texts))
        REQUEST_COUNT.labels(model_type=self.model_type).inc(len(texts))
        REQUEST_DURATION.labels(model_type=self.model_type).observe(processing_time)
        
        return results
    
    async def _batch_processor(self):
        """Background task to process batched requests."""
        self.running = True
        batch = []
        last_batch_time = time.time()
        
        while self.running:
            try:
                # Wait for requests with timeout
                try:
                    request = await asyncio.wait_for(self.queue.get(), timeout=BATCH_TIMEOUT)
                    batch.append(request)
                except asyncio.TimeoutError:
                    pass
                
                # Process batch if conditions are met
                current_time = time.time()
                should_process = (
                    len(batch) >= MAX_BATCH_SIZE or
                    (batch and current_time - last_batch_time >= BATCH_TIMEOUT)
                )
                
                if should_process and batch:
                    await self._process_batch(batch)
                    batch = []
                    last_batch_time = current_time
                
                # Update queue size metric
                QUEUE_SIZE.set(self.queue.qsize())
                
            except Exception as e:
                logger.error(f"Error in batch processor: {e}")
                # Complete all pending futures with error
                for request in batch:
                    if not request.future.done():
                        request.future.set_exception(e)
                batch = []
    
    async def _process_batch(self, batch: List[PredictionRequest]):
        """Process a batch of requests."""
        if not batch:
            return
        
        start_time = time.time()
        texts = [req.text for req in batch]
        
        try:
            # Get predictions
            results = self.model.predict_batch(texts)
            
            # Complete futures
            for request, result in zip(batch, results):
                if not request.future.done():
                    request.future.set_result(result)
            
            # Update metrics
            processing_time = time.time() - start_time
            BATCH_SIZE_HIST.observe(len(batch))
            REQUEST_COUNT.labels(model_type=self.model_type).inc(len(batch))
            REQUEST_DURATION.labels(model_type=self.model_type).observe(processing_time)
            
        except Exception as e:
            logger.error(f"Error processing batch: {e}")
            # Complete all futures with error
            for request in batch:
                if not request.future.done():
                    request.future.set_exception(e)
    
    async def stop(self):
        """Stop the inference server."""
        self.running = False
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass

# Global server instance
_inference_server = None

def get_inference_server() -> BatchedInferenceServer:
    """Get the global inference server instance."""
    global _inference_server
    if _inference_server is None:
        model_type = os.getenv('MODEL_TYPE', 'onnx')
        model_path = os.getenv('MODEL_PATH')
        device = os.getenv('DEVICE', 'cpu')
        
        _inference_server = BatchedInferenceServer(
            model_type=model_type,
            model_path=model_path,
            device=device
        )
        
        # Start Prometheus metrics server
        metrics_port = int(os.getenv('PROMETHEUS_PORT', '9090'))
        start_http_server(metrics_port)
        logger.info(f"Prometheus metrics server started on port {metrics_port}")
    
    return _inference_server

async def predict_sentiment(text: str) -> Dict[str, Any]:
    """Predict sentiment for a single text."""
    server = get_inference_server()
    return await server.predict(text)

async def predict_sentiment_batch(texts: List[str]) -> List[Dict[str, Any]]:
    """Predict sentiment for multiple texts."""
    server = get_inference_server()
    return await server.predict_batch(texts)

# CLI for testing
async def main():
    """Test the inference server."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test inference server")
    parser.add_argument("--model-type", choices=['onnx', 'pytorch'], default='onnx')
    parser.add_argument("--model-path", type=str)
    parser.add_argument("--device", choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument("--text", type=str, default="This movie was amazing!")
    
    args = parser.parse_args()
    
    # Initialize server
    server = BatchedInferenceServer(
        model_type=args.model_type,
        model_path=args.model_path,
        device=args.device
    )
    
    try:
        # Test single prediction
        print(f"Testing with text: {args.text}")
        result = await server.predict(args.text)
        print(f"Result: {result}")
        
        # Test batch prediction
        test_texts = [
            "This movie was absolutely amazing!",
            "Terrible acting and boring plot.",
            "The cinematography was beautiful but confusing story."
        ]
        
        print(f"\nTesting batch prediction with {len(test_texts)} texts...")
        results = await server.predict_batch(test_texts)
        
        for text, result in zip(test_texts, results):
            print(f"Text: {text}")
            print(f"Prediction: {result['label']} (confidence: {result['confidence']:.4f})")
            print()
    
    finally:
        await server.stop()

if __name__ == "__main__":
    asyncio.run(main())
