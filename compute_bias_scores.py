# compute_bias_scores.py
import numpy as np
import datasets
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from helpers import prepare_dataset_nli_hypothesis_only

NUM_PREPROCESSING_WORKERS = 2

def main():
    bias_model_path = "bias_model"      # where train_bias_model.py saved the model
    max_length = 128
    scores_output_path = "snli_bias_scores.npy"

    # Load SNLI and filter unlabeled examples
    dataset = datasets.load_dataset("snli")
    dataset = dataset.filter(lambda ex: ex["label"] != -1)

    train_dataset = dataset["train"]

    # Load bias expert and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(bias_model_path, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(bias_model_path)

    # Preprocess train set (hypothesis-only)
    train_dataset_featurized = train_dataset.map(
        lambda ex: prepare_dataset_nli_hypothesis_only(ex, tokenizer, max_length),
        batched=True,
        num_proc=NUM_PREPROCESSING_WORKERS,
        remove_columns=train_dataset.column_names
    )

    # Minimal training args just for prediction
    args = TrainingArguments(
        output_dir="bias_scores_tmp",
        per_device_eval_batch_size=128,
        do_train=False,
        do_eval=False
    )

    trainer = Trainer(
        model=model,
        args=args,
        tokenizer=tokenizer
    )

    # Use Trainer to get logits on the train set
    preds = trainer.predict(train_dataset_featurized)
    logits = preds.predictions  # shape [N, 3]

    # Convert logits to probabilities via softmax
    logits_tensor = torch.tensor(logits)
    probs = torch.softmax(logits_tensor, dim=-1).numpy()

    # Bias score is max probability over labels
    bias_scores = probs.max(axis=1)   # shape [N]

    print("Computed bias scores for", bias_scores.shape[0], "train examples.")
    print("Scores range:", bias_scores.min(), "to", bias_scores.max())

    # Save to .npy file
    np.save(scores_output_path, bias_scores)
    print("Saved bias scores to", scores_output_path)

if __name__ == "__main__":
    main()
