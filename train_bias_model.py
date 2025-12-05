import datasets
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from helpers import prepare_dataset_nli_hypothesis_only

NUM_PREPROCESSING_WORKERS = 2

def main():
    model_name = "google/electra-small-discriminator"
    max_length = 128
    output_dir = "bias_model"   # folder to save the bias expert

    # Load SNLI
    dataset = datasets.load_dataset("snli")

    # Remove unlabeled SNLI examples (label = -1)
    dataset = dataset.filter(lambda ex: ex["label"] != -1)

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3   # entailed, neutral, contradiction
    )

    # Preprocess train and validation splits (hypothesis-only)
    train_dataset = dataset["train"]
    eval_dataset = dataset["validation"]

    train_dataset_featurized = train_dataset.map(
        lambda ex: prepare_dataset_nli_hypothesis_only(ex, tokenizer, max_length),
        batched=True,
        num_proc=NUM_PREPROCESSING_WORKERS,
        remove_columns=train_dataset.column_names
    )

    eval_dataset_featurized = eval_dataset.map(
        lambda ex: prepare_dataset_nli_hypothesis_only(ex, tokenizer, max_length),
        batched=True,
        num_proc=NUM_PREPROCESSING_WORKERS,
        remove_columns=eval_dataset.column_names
    )

    # Standard training arguments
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

    # Define a simple accuracy metric
    def compute_accuracy(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(-1)
        correct = (preds == labels).sum()
        return {"accuracy": (correct / len(labels)).item()}

    trainer = Trainer(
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
