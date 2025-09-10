#!/usr/bin/env python3
"""
DistilBERT Training Script for Movie Sentiment Analysis

Trains a production-grade DistilBERT model on combined datasets with MLflow tracking.
Supports multiple datasets: IMDb, Amazon Reviews, Sentiment140, GoEmotions.
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, EarlyStoppingCallback,
    DataCollatorWithPadding
)
from datasets import load_dataset, concatenate_datasets, Dataset as HFDataset
import mlflow
import mlflow.pytorch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
import emoji
import contractions
import re
from collections import Counter

# Add backend to path
sys.path.append(str(Path(__file__).parent.parent))

from db.database import engine
from db.models import Review, SentimentLabel
from sqlalchemy.orm import sessionmaker

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

# Model configuration
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.01
GRADIENT_ACCUMULATION_STEPS = 4

# Dataset configuration
DATASETS = {
    "imdb": {"name": "imdb", "split": "train"},
    "amazon": {"name": "amazon_polarity", "split": "train"},
    "sentiment140": {"name": "sentiment140", "split": "train"},
    "goemotions": {"name": "go_emotions", "split": "train"}
}

class SentimentDataset(Dataset):
    """Custom dataset for sentiment analysis."""
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


def preprocess_text(text: str) -> str:
    """
    Comprehensive text preprocessing for sentiment analysis.
    
    Args:
        text: Raw text input
        
    Returns:
        Cleaned and normalized text
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    
    # Normalize emojis
    text = emoji.demojize(text, delimiters=(" ", " "))
    
    # Expand contractions
    text = contractions.fix(text)
    
    # Normalize slang and common abbreviations
    slang_map = {
        'gr8': 'great', 'luv': 'love', 'thx': 'thanks', 'ur': 'your',
        'u': 'you', 'r': 'are', '2': 'to', '4': 'for', 'b': 'be',
        'cuz': 'because', 'w/': 'with', 'w/o': 'without', '&': 'and',
        'n': 'and', 'v': 'very', 'gud': 'good', 'bad': 'bad',
        'awsm': 'awesome', 'sux': 'sucks', 'kewl': 'cool'
    }
    
    for slang, replacement in slang_map.items():
        text = re.sub(r'\b' + slang + r'\b', replacement, text)
    
    # Remove extra whitespace and special characters
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text


def load_external_datasets(dataset_names: List[str]) -> Tuple[List[str], List[int]]:
    """
    Load external datasets for training.
    
    Args:
        dataset_names: List of dataset names to load
        
    Returns:
        Tuple of (texts, labels)
    """
    all_texts = []
    all_labels = []
    
    for dataset_name in dataset_names:
        try:
            logger.info(f"Loading dataset: {dataset_name}")
            
            if dataset_name == "imdb":
                dataset = load_dataset("imdb", split="train")
                texts = [preprocess_text(text) for text in dataset["text"]]
                labels = dataset["label"]  # 0: negative, 1: positive
                
            elif dataset_name == "amazon":
                dataset = load_dataset("amazon_polarity", split="train")
                texts = [preprocess_text(text) for text in dataset["content"]]
                labels = dataset["label"]  # 0: negative, 1: positive
                
            elif dataset_name == "sentiment140":
                dataset = load_dataset("sentiment140", split="train")
                texts = [preprocess_text(text) for text in dataset["text"]]
                # Convert sentiment140 labels: 0: negative, 4: positive
                labels = [0 if label == 0 else 1 for label in dataset["sentiment"]]
                
            elif dataset_name == "goemotions":
                dataset = load_dataset("go_emotions", split="train")
                # Filter for sentiment-related emotions
                sentiment_emotions = {
                    'joy', 'love', 'admiration', 'amusement', 'approval', 'excitement',
                    'gratitude', 'optimism', 'relief', 'pride', 'caring', 'anger',
                    'annoyance', 'disappointment', 'disapproval', 'disgust', 'embarrassment',
                    'fear', 'grief', 'nervousness', 'remorse', 'sadness'
                }
                
                filtered_data = []
                for item in dataset:
                    if any(emotion in sentiment_emotions for emotion in item['emotions']):
                        # Map emotions to binary sentiment
                        emotions = item['emotions']
                        if any(e in ['joy', 'love', 'admiration', 'amusement', 'approval', 
                                   'excitement', 'gratitude', 'optimism', 'relief', 'pride', 'caring'] for e in emotions):
                            label = 1  # positive
                        elif any(e in ['anger', 'annoyance', 'disappointment', 'disapproval', 
                                     'disgust', 'embarrassment', 'fear', 'grief', 'nervousness', 
                                     'remorse', 'sadness'] for e in emotions):
                            label = 0  # negative
                        else:
                            continue
                        
                        filtered_data.append((preprocess_text(item['text']), label))
                
                texts, labels = zip(*filtered_data) if filtered_data else ([], [])
                
            else:
                logger.warning(f"Unknown dataset: {dataset_name}")
                continue
            
            # Filter out empty texts
            filtered_pairs = [(text, label) for text, label in zip(texts, labels) if text.strip()]
            if filtered_pairs:
                texts, labels = zip(*filtered_pairs)
                all_texts.extend(texts)
                all_labels.extend(labels)
                logger.info(f"Loaded {len(texts)} samples from {dataset_name}")
            else:
                logger.warning(f"No valid samples from {dataset_name}")
                
        except Exception as e:
            logger.error(f"Error loading dataset {dataset_name}: {e}")
            continue
    
    return all_texts, all_labels


def load_database_reviews() -> Tuple[List[str], List[int]]:
    """
    Load reviews from the database.
    
    Returns:
        Tuple of (texts, labels)
    """
    try:
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        db = SessionLocal()
        
        reviews = db.query(Review).filter(
            Review.text.isnot(None),
            Review.sentiment_label.isnot(None),
            Review.text != ''
        ).all()
        
        texts = []
        labels = []
        
        for review in reviews:
            if review.text and review.sentiment_label:
                text = preprocess_text(review.text)
                if text.strip():
                    texts.append(text)
                    # Convert sentiment labels to binary
                    if review.sentiment_label == SentimentLabel.POSITIVE:
                        labels.append(1)
                    elif review.sentiment_label == SentimentLabel.NEGATIVE:
                        labels.append(0)
                    else:  # NEUTRAL - skip for binary classification
                        continue
        
        db.close()
        logger.info(f"Loaded {len(texts)} reviews from database")
        return texts, labels
        
    except Exception as e:
        logger.error(f"Error loading database reviews: {e}")
        return [], []


def compute_metrics(eval_pred):
    """Compute metrics for evaluation."""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted')
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def train_model(
    texts: List[str],
    labels: List[int],
    model_name: str = MODEL_NAME,
    output_dir: str = None,
    use_mlflow: bool = True
) -> Dict[str, Any]:
    """
    Train DistilBERT model for sentiment analysis.
    
    Args:
        texts: List of training texts
        labels: List of training labels
        model_name: HuggingFace model name
        output_dir: Output directory for model artifacts
        use_mlflow: Whether to use MLflow tracking
        
    Returns:
        Dictionary with training results
    """
    if output_dir is None:
        output_dir = ARTIFACTS_DIR / f"distilbert_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Training model with {len(texts)} samples")
    logger.info(f"Output directory: {output_dir}")
    
    # Initialize MLflow
    if use_mlflow:
        mlflow.set_experiment("movie_sentiment_analysis")
        mlflow.start_run()
        
        # Log parameters
        mlflow.log_params({
            "model_name": model_name,
            "max_length": MAX_LENGTH,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "num_epochs": NUM_EPOCHS,
            "warmup_steps": WARMUP_STEPS,
            "weight_decay": WEIGHT_DECAY,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "num_samples": len(texts)
        })
    
    try:
        # Load tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2,
            problem_type="single_label_classification"
        )
        
        # Split data
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Create datasets
        train_dataset = SentimentDataset(train_texts, train_labels, tokenizer, MAX_LENGTH)
        val_dataset = SentimentDataset(val_texts, val_labels, tokenizer, MAX_LENGTH)
        
        # Data collator
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=NUM_EPOCHS,
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
            warmup_steps=WARMUP_STEPS,
            weight_decay=WEIGHT_DECAY,
            learning_rate=LEARNING_RATE,
            logging_dir=str(output_dir / "logs"),
            logging_steps=100,
            evaluation_strategy="steps",
            eval_steps=500,
            save_strategy="steps",
            save_steps=500,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            fp16=torch.cuda.is_available(),
            dataloader_num_workers=4,
            remove_unused_columns=False,
            report_to="none"  # Disable wandb/tensorboard
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
        )
        
        # Train model
        logger.info("Starting training...")
        train_result = trainer.train()
        
        # Evaluate model
        logger.info("Evaluating model...")
        eval_result = trainer.evaluate()
        
        # Save model and tokenizer
        trainer.save_model()
        tokenizer.save_pretrained(output_dir)
        
        # Save training metadata
        metadata = {
            "model_name": model_name,
            "training_samples": len(texts),
            "validation_samples": len(val_texts),
            "training_accuracy": train_result.training_loss,
            "validation_accuracy": eval_result["eval_accuracy"],
            "validation_f1": eval_result["eval_f1"],
            "validation_precision": eval_result["eval_precision"],
            "validation_recall": eval_result["eval_recall"],
            "training_time": train_result.metrics["train_runtime"],
            "timestamp": datetime.now().isoformat()
        }
        
        with open(output_dir / "training_metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        # Log metrics to MLflow
        if use_mlflow:
            mlflow.log_metrics({
                "train_loss": train_result.training_loss,
                "eval_accuracy": eval_result["eval_accuracy"],
                "eval_f1": eval_result["eval_f1"],
                "eval_precision": eval_result["eval_precision"],
                "eval_recall": eval_result["eval_recall"],
                "train_runtime": train_result.metrics["train_runtime"]
            })
            
            # Log model
            mlflow.pytorch.log_model(
                pytorch_model=model,
                artifact_path="model",
                registered_model_name="movie_sentiment_distilbert"
            )
        
        logger.info("Training completed successfully!")
        logger.info(f"Validation F1: {eval_result['eval_f1']:.4f}")
        logger.info(f"Validation Accuracy: {eval_result['eval_accuracy']:.4f}")
        
        return {
            "success": True,
            "output_dir": str(output_dir),
            "metrics": eval_result,
            "metadata": metadata
        }
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        if use_mlflow:
            mlflow.log_param("error", str(e))
        return {
            "success": False,
            "error": str(e)
        }
    
    finally:
        if use_mlflow:
            mlflow.end_run()


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train DistilBERT for sentiment analysis")
    parser.add_argument("--datasets", nargs="+", default=["imdb", "amazon"],
                       help="Datasets to use for training")
    parser.add_argument("--output", type=str, default=None,
                       help="Output directory for model artifacts")
    parser.add_argument("--mlflow", action="store_true", default=True,
                       help="Use MLflow tracking")
    parser.add_argument("--include-db", action="store_true", default=True,
                       help="Include database reviews in training")
    parser.add_argument("--max-samples", type=int, default=50000,
                       help="Maximum samples per dataset")
    
    args = parser.parse_args()
    
    logger.info("Starting DistilBERT training...")
    logger.info(f"Datasets: {args.datasets}")
    logger.info(f"Include database: {args.include_db}")
    
    # Load external datasets
    external_texts, external_labels = load_external_datasets(args.datasets)
    
    # Limit samples if specified
    if args.max_samples and len(external_texts) > args.max_samples:
        indices = np.random.choice(len(external_texts), args.max_samples, replace=False)
        external_texts = [external_texts[i] for i in indices]
        external_labels = [external_labels[i] for i in indices]
    
    # Load database reviews
    db_texts, db_labels = [], []
    if args.include_db:
        db_texts, db_labels = load_database_reviews()
    
    # Combine all data
    all_texts = external_texts + db_texts
    all_labels = external_labels + db_labels
    
    logger.info(f"Total training samples: {len(all_texts)}")
    logger.info(f"External samples: {len(external_texts)}")
    logger.info(f"Database samples: {len(db_texts)}")
    
    if len(all_texts) == 0:
        logger.error("No training data available!")
        return
    
    # Check class balance
    label_counts = Counter(all_labels)
    logger.info(f"Class distribution: {dict(label_counts)}")
    
    # Train model
    result = train_model(
        texts=all_texts,
        labels=all_labels,
        output_dir=args.output,
        use_mlflow=args.mlflow
    )
    
    if result["success"]:
        logger.info("Training completed successfully!")
        logger.info(f"Model saved to: {result['output_dir']}")
    else:
        logger.error(f"Training failed: {result['error']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
