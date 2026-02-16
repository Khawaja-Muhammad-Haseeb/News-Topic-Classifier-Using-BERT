import os
import streamlit as st
import torch
from transformers import BertTokenizer, BertForSequenceClassification


@st.cache_resource
def load_model(model_dir: str = "./bert-news-classifier-final"):
    """Load model/tokenizer from `model_dir` if available, otherwise fallback to pretrained BERT."""
    if os.path.isdir(model_dir):
        try:
            model = BertForSequenceClassification.from_pretrained(model_dir)
            tokenizer = BertTokenizer.from_pretrained(model_dir)
        except Exception:
            model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=4)
            tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    else:
        model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=4)
        tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return model, tokenizer, device


model, tokenizer, device = load_model()
class_names = ["World", "Sports", "Business", "Sci/Tech"]


st.set_page_config(page_title="BERT News Classifier")
st.title("BERT News Classifier")
st.markdown("Classify news articles into: World, Sports, Business, or Sci/Tech")

text_input = st.text_area("Enter news article text:", height=200)

if st.button("Classify"):
    if not text_input:
        st.warning("Please enter some text to classify.")
    else:
        inputs = tokenizer(
            text_input,
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0].cpu().numpy()
            pred_idx = int(probs.argmax())
            confidence = float(probs[pred_idx])

        st.success(f"Predicted category: {class_names[pred_idx]}")
        st.write(f"Confidence: {confidence:.2%}")

        # Show all probabilities as a table
        prob_rows = [{"label": class_names[i], "probability": f"{probs[i]*100:.2f}%"} for i in range(len(class_names))]
        st.table(prob_rows)
