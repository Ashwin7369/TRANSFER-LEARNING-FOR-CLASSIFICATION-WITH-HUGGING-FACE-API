import numpy as np
from datasets import load_from_disk
from sklearn.metrics import accuracy_score
from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments

def compute_metrics(eval_pred):
    """Module 2: Evaluate Metrics Calculation Function"""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, predictions)}

def apply_transfer_learning():
    """Module 3: Pre-trained Model Loading & Fine-tuning"""
    print("Loading preprocessed dataset from disk...")
    tokenized_datasets = load_from_disk("./processed_data")

    print("Loading Pre-trained DistilBERT Model...")
    # Transfer Learning: Loading a pretrained model with binary classification head
    model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

    print("Configuring Training Arguments...")
    training_args = TrainingArguments(
        output_dir="./transfer_learning_experiment",
        eval_strategy="epoch",  # Evaluate metric at end of each epoch
        num_train_epochs=3,           # Very fast training
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=2e-5,
    )

    print("Setting up Trainer for Fine Tuning (Transfer Learning)...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
        compute_metrics=compute_metrics,
    )

    print("Starting Training Wrapper...")
    trainer.train()
    print("Transfer Learning Lab Complete!")

if __name__ == "__main__":
    apply_transfer_learning()
