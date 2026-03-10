# Transfer Learning for Classification with Hugging Face

This is a simple, lightweight lab experiment demonstrating **Transfer Learning** for NLP sequence classification using the Hugging Face `transformers` and `datasets` libraries.

## 📌 Project Overview
The goal of this project is to take a pre-trained language model (`distilbert-base-uncased`) and fine-tune it on a new task: classifying movie reviews from the `rotten_tomatoes` dataset as either positive or negative. This is the core concept of transfer learning—leveraging existing knowledge from a large model and adapting it to a specific, smaller domain.

To keep the experiment fast and executable on a standard local machine, the dataset is heavily subsampled (500 training samples, 100 test samples).

## 🚀 The 4 Core Modules Used
The project is built around these fundamental libraries/modules:
1. **`datasets`**: For easily downloading and managing the `rotten_tomatoes` dataset.
2. **`transformers`**: Hugging Face's library for NLP. We use `AutoTokenizer` (to process text), `AutoModelForSequenceClassification` (the pre-trained model with a new classification head), and `Trainer` (for managing the training loop).
3. **`numpy`**: Used to process predictions and compute the "argmax" to find the predicted label.
4. **`sklearn.metrics`**: Specifically `accuracy_score` to evaluate exactly how well our model performs after transferring its knowledge.

## 📂 Project Structure
The experiment is intentionally split into two distinct steps to reflect best practices:

- **`preprocess.py`**: Downloads the dataset, initializes the tokenizer, converts raw text sentences into integer token arrays, subsamples the data for speed, and saves the ready-to-use dataset locally to `./processed_data`.
- **`train.py`**: Loads the preprocessed data, downloads the pre-trained DistilBERT model weights, swaps the "head" of the model to support binary classification (2 labels), configures the hyperparameters, and executes the fine-tuning training loop using the `Trainer` API.

## 🛠 Setup & Installation

Before running the code, ensure the dependencies are installed inside a virtual environment.

```zsh
# 1. Create a virtual environment
python3 -m venv venv

# 2. Activate the virtual environment
source venv/bin/activate

# 3. Install required packages
pip install datasets transformers scikit-learn torch accelerate
```

## ⏳ How to Run the Experiment

Make sure your virtual environment is active, then run the two scripts in order:

**1. Prepare the Data**
```zsh
python preprocess.py
```
*(This will download DistilBERT's vocabulary, tokenize the dataset, and save it to `./processed_data`)*

**2. Run Transfer Learning (Fine-Tuning)**
```zsh
python train.py
```
*(This will download the DistilBERT model, set up the training loop, train for 3 epochs, and output the model evaluation accuracy at each step)*

## 📊 Expected Output
During training, the `Trainer` will evaluate the model after each epoch. You should see an output log similar to this, showing the model evaluating its accuracy over time:

```text
{'eval_loss': '0.5418', 'eval_accuracy': '0.79', 'epoch': '1'}
...
Transfer Learning Lab Complete!
```
