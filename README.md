# COVID-19 Tweet Sentiment Analysis
<img width="621" height="870" alt="image" src="https://github.com/user-attachments/assets/637dd87e-0444-49b5-8803-44fed113ef61" />


Three-class sentiment classification (**Negative / Neutral / Positive**) of COVID-19 tweets using a Simple RNN, a Bidirectional LSTM and a fine-tuned DistilBERT, deployed with Streamlit.

## Results

Evaluated on a held-out stratified test set of 8,221 tweets.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| **DistilBERT** | **0.9106** | **0.9115** | **0.8953** | **0.9026** |
| BiLSTM | 0.8368 | 0.8325 | 0.8155 | 0.8229 |
| Simple RNN | 0.7765 | 0.7590 | 0.7617 | 0.7592 |

DistilBERT performs best because it starts from pretrained language knowledge and uses self-attention over the whole tweet. The BiLSTM beats the Simple RNN thanks to its gating mechanism and by reading the text in both directions.

## Dataset

[COVID-19 NLP Text Classification](https://www.kaggle.com/datasets/datatattle/covid-19-nlp-text-classification) (`Corona_NLP_train.csv`, loaded with `encoding="ISO-8859-1"`).

The original five labels are merged into three: the "Extremely" classes join Negative and Positive.

## Pipeline

1. **Exploration:** class distribution and tweet length. The data is moderately imbalanced, with Neutral as the minority class.
2. **Preprocessing:** removal of URLs, HTML tags and mentions, emoji conversion, contraction expansion, stopword removal (negations kept) and lemmatization. DistilBERT receives lightly cleaned text.
3. **Split:** stratified train / validation / test.
4. **Models:**
   - Simple RNN and BiLSTM: Keras tokenizer, padded sequences (length 50), class weights and early stopping.
   - DistilBERT (`distilbert-base-uncased`): max length 128, learning rate 2e-5, batch size 16, 3 epochs, weight decay 0.01.
5. **Evaluation:** accuracy, precision, recall, F1 and confusion matrices.

TF-IDF is not used, since all three models work on token sequences.

## Project Structure

```
├── NLP_Sentiment_Analysis.ipynb   # training, evaluation and analysis
├── app.py                         # Streamlit application
├── preprocess.py                  # preprocessing shared by notebook and app
├── requirements.txt
└── README.md
```

The trained models (`saved_models/`) are not stored in the repository because of their size. Running the notebook recreates them.

## How to Run

1. Open the notebook in Google Colab and select a T4 GPU runtime.
2. Run all cells and upload `Corona_NLP_train.csv` when asked.
3. Download `nlp_submission.zip`, which contains the models and application files.

To run the app locally, unzip the archive and execute:

```bash
pip install -r requirements.txt
streamlit run app.py
```
https://drive.google.com/file/d/1A-ZPdMmeFeGAaBVDUwflgbLTTDbTGujm/view?usp=drive_web

## Limitations

Sarcasm and ambiguous neutral tweets remain difficult, and merging the labels loses the difference between mild and strong sentiment.
