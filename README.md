# BERT News Classification

Overview
--------
Fine-tune `bert-base-uncased` on the AG News dataset (4 classes: World, Sports, Business, Sci/Tech) using Hugging Face Transformers (PyTorch).

Prerequisites
-------------
- Python 3.8+
- pip
- (Optional) CUDA GPU for faster training


Quickstart
----------
1. Open and run `BERT_News_Classification.ipynb` end-to-end.
2. The notebook uses the Hugging Face `Trainer` API to fine-tune the model.

Save & deploy
-------------
After training the notebook saves model and tokenizer.

You can build a small demo with Streamlit or Gradio using the saved model.

Files
-----
- `BERT_News_Classification.ipynb` — full notebook (tokenization, training, evaluation, save)
- `app.py` — Demo of the model

Notes
-----
- This repository's notebook uses PyTorch + Hugging Face Trainer (not TensorFlow).
- Use a GPU for feasible training times; otherwise reduce batch size or train on a subset for testing.
