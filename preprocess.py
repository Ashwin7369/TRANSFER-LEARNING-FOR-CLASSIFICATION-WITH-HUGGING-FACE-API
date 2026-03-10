from datasets import load_dataset
from transformers import AutoTokenizer

def preprocess_data():
    """Module 1: Data Preprocessing"""
    print("Loading raw dataset...")
    # Using small rotten_tomatoes dataset for fast lab experiments
    dataset = load_dataset("rotten_tomatoes")

    print("Initializing DistilBERT tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

    print("Tokenizing data...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True)

    # Subsample data to make things very fast
    tokenized_datasets["train"] = tokenized_datasets["train"].shuffle(seed=42).select(range(500))
    tokenized_datasets["test"] = tokenized_datasets["test"].shuffle(seed=42).select(range(100))

    # Save to disk to decouple preprocessing from training
    print("Saving processed datasets...")
    tokenized_datasets.save_to_disk("./processed_data")
    print("Data Preprocessing Module Complete!")

if __name__ == "__main__":
    preprocess_data()
