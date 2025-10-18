#  Twitter Sentiment Analysis – ML Pipeline (Logistic Regression, SVM, SGD, Ensemble)

Social media platforms like Twitter are filled with opinions — from *pure joy* to *absolute rage*.  
But can we **teach a machine to understand emotions in text?**

This project attempts exactly that — using **classic Machine Learning models** to classify tweets as **Positive or Negative**.

---

## 📌 Project Goal

Build a **reliable sentiment classification model** that:

✅ Takes in **raw tweet text**  
✅ Automatically **cleans, preprocesses, stems, and vectorizes it**  
✅ Outputs **"Positive" or "Negative"** sentiment

The final product is saved as a **binary file (`twitter_sentiment_analysis.pkl`)** so it can be used anywhere — even in APIs or apps.

---

## 📂 Dataset

This project uses the **Sentiment140 Twitter Dataset** from Kaggle:

🔗 https://www.kaggle.com/datasets/kazanova/sentiment140

| Rows | Columns | Labels |
|--------|---------|----------------|
| 1,600,000 tweets | target, text, user, date, etc. | `0 = Negative`, `4 → converted to 1 = Positive` |

---

## 🛠️ Preprocessing Strategy

Tweets are **messy**, so each input undergoes:

| Step | Description |
|------|-------------|
| Cleaning | Remove special characters, numbers, and punctuation |
| Lowercasing | Standardize text |
| Tokenization | Split into words |
| Stopword Removal | Remove words like “is”, “the”, “an” |
| **Stemming (PorterStemmer)** | `loved → love`, `working → work` |
| **TF-IDF Vectorization (1-2 grams)** | Capture context like “not good”, “very happy” |

---

## 🤖 Models Trained & Compared

| Model | Accuracy (Test Set) | Observation |
|--------|--------------------|-------------|
| Logistic Regression (Baseline) | ~77% | Simple but effective |
| **Logistic Regression (Tuned TF-IDF)** | **79.22% ✅ (Best Performer)** | Final choice |
| Linear SVM (LinearSVC) | ~78–80% | Strong but slightly unstable |
| SGDClassifier (Hinge Loss) | ~78% | Fast and lightweight |
| Voting Ensemble (LogReg + SVM + SGD) | ~79% | No significant gain |

**Final Winner → LogisticRegression with tuned TF-IDF (ngram 1–2, min_df=3, max_df=0.9)**

---

## 🚀 Final Pipeline Architecture

The entire process is wrapped inside a **Scikit-learn Pipeline**, so raw text can directly be passed for prediction:

