<div align="center">

# Sentiment Analysis on Amazon Reviews

**Comparing nine machine learning and deep learning models on 100,800 Amazon reviews.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

</div>

## Overview

The notebook cleans the review text, explores it, then trains several models to decide whether a review is positive or negative. The two classes are almost even: 50,515 positive and 50,285 negative.

## Results

Accuracy on 25,200 reviews held back for testing:

| Model | Type | Accuracy |
|---|---|---|
| GRU | Deep learning | 84.8% |
| Random Forest | TF-IDF | 83.4% |
| LightGBM | TF-IDF | 83.1% |
| XGBoost | TF-IDF | 82.7% |
| Bidirectional LSTM | Deep learning | 82.3% |
| Naive Bayes | TF-IDF | 81.8% |
| Simple RNN | Deep learning | 80.8% |
| Gradient Boosting | TF-IDF | 76.4% |
| Decision Tree | TF-IDF | 71.6% |

The Bidirectional LSTM reached a ROC AUC of 0.89 and the Simple RNN 0.87.

**Notes:** the deep learning models overfit early, so early stopping matters. The GRU score comes from an earlier run saved in the notebook, so rerun it before relying on it.

## Method

1. **Clean:** lowercase the text, remove links and symbols, expand contractions, remove stop words and lemmatize.
2. **Explore:** check class balance, review length and word clouds.
3. **Train:** TF-IDF features for the classic models, padded word sequences for the neural networks.
4. **Evaluate:** accuracy, precision, recall, F1 and ROC AUC.

## Run it

```bash
git clone https://github.com/AsadAli2k18/Sentiment-Analysis-on-Amazon-Reviews-and-Evaluation.git
cd Sentiment-Analysis-on-Amazon-Reviews-and-Evaluation
pip install pandas numpy matplotlib seaborn wordcloud nltk emoji scikit-learn xgboost lightgbm tensorflow jupyter
jupyter notebook AMLProjectcode.ipynb
```

The dataset is not included. The notebook expects `dataset/amazon_review.csv` with a `review` column and a `sentiment` column, where 1 is positive and 0 is negative. Remove the placeholder file named `dataset` before creating the folder.
