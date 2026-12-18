# Urdu Movie Reviews Sentiment Analysis

## Project Overview

This project focuses on sentiment analysis of Urdu movie reviews using Machine Learning. It classifies reviews into two categories: **Positive and Negative**.

The project uses the IMDb Urdu Reviews dataset and a custom Urdu stopwords list containing 586 words to preprocess text and improve sentiment classification.

## Project Workflow

1. **Data Loading:** Loaded the IMDb Urdu movie reviews dataset using Pandas.
2. **Text Preprocessing:** Normalized Urdu text by removing English and Urdu digits, punctuation, special characters, and extra spaces.
3. **Tokenization:** Split reviews into individual words.
4. **Stopword Removal:** Removed 586 Urdu stopwords using a separate custom stopwords file.
5. **Word Cloud:** Visualized frequently occurring Urdu words with right-to-left text support.
6. **Feature Extraction:** Experimented with Unigrams, Bigrams, Trigrams, CountVectorizer, and TF-IDF.
7. **Model Training:** Implemented and compared five machine learning classifiers.
8. **Model Evaluation:** Used accuracy, precision, recall, F1-score, and 5-fold Stratified Cross-Validation.
9. **Ensemble Learning:** Implemented a Hard Voting Classifier combining Naive Bayes, SVM, and Random Forest.

## Model Performance

The following results are reported in the notebook:

| Model | Accuracy |
|---|---:|
| Naive Bayes | 83% |
| SVM (Linear SVC) | 84% |
| Decision Tree | 67% |
| Random Forest | 81% |
| K-Nearest Neighbors (KNN) | 70% |

**Best Individual Model:** SVM achieved the highest reported accuracy of 84%.

## Ensemble Learning Results

A Hard Voting Classifier was implemented by combining three models:

- Naive Bayes
- Support Vector Machine (SVM)
- Random Forest

The ensemble achieved almost the same accuracy as SVM alone and did not provide a significant improvement.

### Why Were the Results Almost the Same?

**1. SVM Was Already the Strongest Learner**

SVM performed best on this Urdu text classification task. It handles high-dimensional text features, such as TF-IDF, effectively. Its strong predictions may have dominated the voting process.

**2. Lack of Model Diversity**

Ensemble methods generally perform better when their individual models make different types of errors. In this experiment, Naive Bayes and Random Forest did not contribute sufficiently different predictions to improve the overall result.

**3. Relatively Clear Sentiment Patterns**

If sentiment patterns in the reviews are relatively clear, a strong individual classifier like SVM may already capture them effectively, leaving limited room for improvement through ensemble learning.

### Ensemble Trade-offs

Although ensemble learning combines multiple classifiers, this experiment also highlighted some limitations:

- Increased computational complexity.
- Longer training time compared to using a single SVM model.
- Reduced interpretability.
- No significant accuracy improvement over the best individual classifier.

## Installation & Usage

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd Urdu-Movie-Reviews-Sentiment-Analysis
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```
**Urdu Font:** The notebook uses `arial.ttf` for Urdu word cloud generation. If the font is not available on your system, you can download an Urdu-compatible font from [Google Fonts – Noto Nastaliq Urdu](https://fonts.google.com/noto/specimen/Noto+Nastaliq+Urdu).
## Dataset
The IMDb Urdu Movie Reviews dataset is available on Kaggle.
https://www.kaggle.com/datasets/akkefa/imdb-dataset-of-50k-movie-translated-urdu-reviews

## Future Improvements

- Improve Urdu text normalization and spelling standardization.
- Refine the Urdu stopwords list for sentiment analysis.
- Experiment with word embeddings such as Word2Vec and FastText.
- Explore advanced ensemble techniques.
- Further optimize model parameters to improve classification performance.

## Conclusion

This project demonstrates the application of machine learning techniques to Urdu movie review sentiment analysis. Different classifiers were evaluated, with SVM achieving the highest individual model accuracy.

The ensemble experiment also demonstrated that combining multiple classifiers does not necessarily improve performance when one individual model is already strong.

The project provides a practical exploration of Urdu text preprocessing, feature extraction, classification, and model evaluation.
