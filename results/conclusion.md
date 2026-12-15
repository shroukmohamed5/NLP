
- **Best model:** DistilBERT, test accuracy 0.9106, macro-F1 0.9026.
- **Ranking by macro-F1:** DistilBERT (0.9026), BiLSTM (0.8229), Simple RNN (0.7592).
- **Why it performed best:** it starts from pretrained language knowledge and uses self-attention over the whole tweet.
- **Why Simple RNN is usually weaker than LSTM:** vanishing gradients and a single overwritten hidden state (BiLSTM minus RNN here: +0.0637).
- **Why DistilBERT understands context better than LSTM:** every token attends to all other tokens, giving context-dependent representations learned during pretraining.
- **Limitations / future work:** sarcasm and ambiguous neutral tweets remain hard; the labels merge strong and mild sentiment; try hyper-parameter tuning and COVID-specific pretrained models.
