# train_debiased_model.py

import numpy as np
import datasets
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments
from helpers import prepare_dataset_nli, DebiasedTrainer  # prepare_dataset_nli already exists
                                                          # DebiasedTrainer we added

NUM_PREPROCESSING_WORKERS = 2

def main():
    model_name = "google/electra-small-discriminator"
    max_length = 128
    bias_scores_path = "snli_bias_scores.npy"
    output_dir = "debiased_model"

    # Load SNLI and filter unlabeled examples
    dataset = datasets.load_dataset("snli")
    dataset = dataset.filter(lambda ex: ex["label"] != -1)

    train_dataset = dataset["train"]
    eval_dataset = dataset["validation"]

    # Load bias scores (b(x) = max_y q_bias(y|x)) for train set
    bias_scores = np.load(bias_scores_path)   # shape [N]
    assert len(bias_scores) == len(train_dataset), "Mismatch between bias scores and train dataset size."

    # Define weights w(x) = (1 - b(x))^alpha
    alpha = 1.0
    weights = (1.0 - bias_scores) ** alpha
    # Optional: clip minimum weight
    min_w = 0.05
    weights = np.maximum(weights, min_w).astype("float32")

    # Load tokenizer and full model
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3
    )

    # Preprocess train & eval with full NLI inputs (premise + hypothesis)
    train_dataset_featurized = train_dataset.map(
        lambda ex: prepare_dataset_nli(ex, tokenizer, max_length),
        batched=True,
        num_proc=NUM_PREPROCESSING_WORKERS,
        remove_columns=train_dataset.column_names
    )

    eval_dataset_featurized = eval_dataset.map(
        lambda ex: prepare_dataset_nli(ex, tokenizer, max_length),
        batched=True,
        num_proc=NUM_PREPROCESSING_WORKERS,
        remove_columns=eval_dataset.column_names
    )

    # Attach weights to the *featurized* train dataset, using indices
    def add_weight(example, idx):
        return {"weight": float(weights[idx])}

    train_dataset_featurized = train_dataset_featurized.map(
        add_weight,
        with_indices=True
    )

    # Standard training args (same as baseline / bias model for fair comparison)
    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=3,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        learning_rate=5e-5,
        weight_decay=0.01,
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy"
    )

    # Reuse accuracy metric
    def compute_accuracy(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(-1)
        correct = (preds == labels).sum()
        return {"accuracy": (correct / len(labels)).item()}

    trainer = DebiasedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset_featurized,
        eval_dataset=eval_dataset_featurized,
        tokenizer=tokenizer,
        compute_metrics=compute_accuracy
    )

    trainer.train()
    trainer.save_model(output_dir)

if __name__ == "__main__":
    main()
