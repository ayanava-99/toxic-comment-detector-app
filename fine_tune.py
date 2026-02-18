"""
Fine-tune DistilBERT on Toxic Comment Dataset for binary toxicity classification.

Uses HuggingFace datasets library for easy data loading (no Kaggle credentials needed).

Usage:
    python fine_tune.py
"""

import os
import numpy as np
from sklearn.model_selection import train_test_split
from datasets import load_dataset, Dataset
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch


# Configuration
MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "./model/toxic-detector"
MAX_LENGTH = 256
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
SAMPLE_SIZE = 50000  # Use subset for faster training


def load_toxic_dataset():
    """Load toxic comment dataset from HuggingFace."""
    print("[DOWNLOAD] Loading toxic comment dataset from HuggingFace...")
    
    # Load the civil_comments dataset which has toxicity labels
    dataset = load_dataset("google/civil_comments", split="train")
    
    print(f"[OK] Loaded {len(dataset)} samples")
    
    # Sample for faster training
    if SAMPLE_SIZE and SAMPLE_SIZE < len(dataset):
        dataset = dataset.shuffle(seed=42).select(range(SAMPLE_SIZE))
        print(f"[INFO] Sampled {SAMPLE_SIZE} examples for training")
    
    return dataset


def preprocess_dataset(dataset):
    """Preprocess the dataset for binary classification."""
    print("[PROCESS] Preprocessing dataset...")
    
    def create_binary_label(example):
        # toxicity score > 0.5 = toxic
        example['is_toxic'] = 1 if example['toxicity'] >= 0.5 else 0
        return example
    
    dataset = dataset.map(create_binary_label)
    
    # Count toxic/non-toxic
    toxic_count = sum(1 for ex in dataset if ex['is_toxic'] == 1)
    total = len(dataset)
    
    print(f"   Total samples: {total}")
    print(f"   Toxic: {toxic_count} ({100*toxic_count/total:.1f}%)")
    print(f"   Non-toxic: {total - toxic_count} ({100*(total-toxic_count)/total:.1f}%)")
    
    return dataset


def tokenize_data(dataset, tokenizer):
    """Tokenize the dataset using DistilBERT tokenizer."""
    print("[TOKENIZE] Tokenizing data...")
    
    def tokenize_function(examples):
        return tokenizer(
            examples['text'],
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False
        )
    
    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=[col for col in dataset.column_names if col not in ['is_toxic']]
    )
    
    # Rename label column
    tokenized = tokenized.rename_column('is_toxic', 'labels')
    
    return tokenized


def compute_metrics(eval_pred):
    """Compute evaluation metrics."""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='binary'
    )
    accuracy = accuracy_score(labels, predictions)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def train_model(train_dataset, val_dataset, tokenizer):
    """Fine-tune DistilBERT on the toxic comment dataset."""
    print("[TRAIN] Starting model training...")
    
    # Load pre-trained model
    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={0: "non-toxic", 1: "toxic"},
        label2id={"non-toxic": 0, "toxic": 1}
    )
    
    # Data collator for dynamic padding
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=100,
        warmup_steps=500,
        fp16=torch.cuda.is_available(),
        report_to="none"
    )
    
    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )
    
    # Train!
    trainer.train()
    
    return trainer, model


def save_model(model, tokenizer):
    """Save the fine-tuned model and tokenizer."""
    print(f"[SAVE] Saving model to {OUTPUT_DIR}...")
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print("[OK] Model saved successfully!")


def main():
    """Main training pipeline."""
    print("=" * 60)
    print("Toxic Comment Detector - Fine-tuning Pipeline")
    print("=" * 60)
    
    # Check for GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[DEVICE] Using device: {device}")
    if device == "cpu":
        print("   [WARNING] Training on CPU will be slow. Consider using GPU.")
    
    # Load dataset from HuggingFace
    dataset = load_toxic_dataset()
    
    # Preprocess
    dataset = preprocess_dataset(dataset)
    
    # Split data
    print("[SPLIT] Splitting data...")
    dataset = dataset.train_test_split(test_size=0.1, seed=42)
    train_data = dataset['train']
    val_data = dataset['test']
    print(f"   Train: {len(train_data)}, Validation: {len(val_data)}")
    
    # Load tokenizer
    print("[TOKENIZER] Loading tokenizer...")
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
    
    # Tokenize datasets
    train_dataset = tokenize_data(train_data, tokenizer)
    val_dataset = tokenize_data(val_data, tokenizer)
    
    # Train model
    trainer, model = train_model(train_dataset, val_dataset, tokenizer)
    
    # Final evaluation
    print("\n[EVAL] Final Evaluation:")
    eval_results = trainer.evaluate()
    for key, value in eval_results.items():
        print(f"   {key}: {value:.4f}")
    
    # Save model
    save_model(model, tokenizer)
    
    print("\n" + "=" * 60)
    print("[DONE] Training complete!")
    print(f"   Model saved to: {OUTPUT_DIR}")
    print("   You can now run: streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
