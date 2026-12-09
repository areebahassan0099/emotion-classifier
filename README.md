# Emotion Classifier: NLP Multiclass Text Classification

A machine learning web app that reads a short English sentence and predicts which of six emotions it expresses: **sadness, joy, love, anger, fear, surprise**. It shows the predicted class and a confidence score for every emotion.

**Live app:** [https://emotion-classifier-fa24-bbd-086.streamlit.app/]

**Author:** Areeba Hassan, COMSATS University

---

## Dataset

- **Name:** Emotion (dair-ai/emotion)
- **Source:** https://huggingface.co/datasets/dair-ai/emotion
- **Input column:** `text` (short English sentences)
- **Target column:** `label` (mapped to emotion names: 0 = sadness, 1 = joy, 2 = love, 3 = anger, 4 = fear, 5 = surprise)
- **Size used:** 16,000 training rows, 15,999 after removing 1 duplicate
- **Classes:** 6 (imbalanced: joy is about 9 to 10 times larger than surprise)
- **Missing values:** none

## Pipeline

1. **Exploration:** dataset info, class distribution chart, missing values and duplicate check.
2. **Text cleaning:**
   - lowercasing
   - removing URLs, punctuation, numbers and symbols
   - tokenizing
   - stopword removal (negations such as "not", "no", "nor", "never" are kept, since they change the meaning of an emotion)
   - lemmatization (NLTK WordNet)
3. **Train/test split:** 80/20, stratified so each emotion keeps the same proportion in both sets.
4. **Text representation:** TF-IDF (10,000 features, unigrams and bigrams), fitted on the training set only.
5. **Models trained:** Multinomial Naive Bayes and Logistic Regression (with balanced class weights).
6. **Evaluation:** accuracy, precision, recall, F1-score, macro F1 and confusion matrix.

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| Multinomial Naive Bayes | 0.7425 | 0.5425 |
| **Logistic Regression** | **0.8922** | **0.8608** |

**Best model: Logistic Regression.** Naive Bayes favoured the large classes and almost never predicted surprise or love (recall 0.04 and 0.15). Logistic Regression with balanced class weights reached a recall of 0.85 to 0.93 on every class. Its most common mistake is predicting love for sentences that are actually joy.

Confusion matrices for both models are in `confusion_matrices.png`.

## Limitations

- The dataset labels were assigned automatically from hashtags, so some labels are noisy.
- The model only works on English text.
- Rare classes (surprise, love) have lower precision than the large classes.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit web application |
| `model.pkl` | Trained Logistic Regression model |
| `vectorizer.pkl` | Fitted TF-IDF vectorizer |
| `requirements.txt` | Python dependencies |
| `emotion_classification.ipynb` | Full notebook: exploration, cleaning, training, evaluation |
| `confusion_matrices.png` | Confusion matrices for both models |

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

The saved model was created with scikit-learn 1.6.1, so use that version to avoid loading warnings.
