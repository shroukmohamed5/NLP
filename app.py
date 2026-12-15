import json
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

from preprocess import clean_for_transformer, clean_text

MODELS = Path(__file__).parent / "saved_models"
KERAS_FILES = {"BiLSTM": "lstm_model.keras", "Simple RNN": "rnn_model.keras"}

st.set_page_config(page_title="COVID-19 Tweet Sentiment", page_icon="\U0001F4AC")


def load_pickle(name):
    with open(MODELS / name, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_keras(filename):
    from tensorflow.keras.models import load_model
    config = json.loads((MODELS / "sequence_config.json").read_text())
    return load_model(MODELS / filename), load_pickle("keras_tokenizer.pkl"), config


@st.cache_resource
def load_bert():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = MODELS / "bert_sentiment_model"
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    return model, AutoTokenizer.from_pretrained(path)


def predict(choice, text):
    if choice == "DistilBERT":
        import torch
        model, tok = load_bert()
        inputs = tok(clean_for_transformer(text), truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            return torch.softmax(model(**inputs).logits, dim=1)[0].tolist()
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    model, tok, cfg = load_keras(KERAS_FILES[choice])
    seq = tok.texts_to_sequences([clean_text(text)])
    padded = pad_sequences(seq, maxlen=cfg["max_len"], padding=cfg["padding"], truncating=cfg["truncating"])
    return model.predict(padded, verbose=0)[0].tolist()


st.title("COVID-19 Tweet Sentiment Analysis")

available = []
if (MODELS / "bert_sentiment_model" / "config.json").exists():
    available.append("DistilBERT")
available += [name for name, f in KERAS_FILES.items() if (MODELS / f).exists()]
if not available:
    st.error("No trained models found. Put the saved_models folder next to app.py.")
    st.stop()

choice = st.selectbox("Model", available)
text = st.text_area("Tweet or text (English)", height=130,
                    placeholder="Grocery workers are doing an amazing job during the lockdown!")

if st.button("Predict", type="primary"):
    usable = clean_for_transformer(text) if choice == "DistilBERT" else clean_text(text)
    if not usable:
        st.warning("Please enter some meaningful text.")
    else:
        with st.spinner("Predicting..."):
            probs = predict(choice, text)
        classes = list(load_pickle("label_encoder.pkl").classes_)
        best = max(range(len(probs)), key=probs.__getitem__)
        left, right = st.columns(2)
        left.metric("Predicted sentiment", classes[best])
        right.metric("Confidence", f"{probs[best]:.1%}")
        st.subheader("Class probabilities")
        table = pd.DataFrame({"Class": classes, "Probability": probs}).set_index("Class")
        st.bar_chart(table)
        st.dataframe(table.style.format("{:.2%}"))
