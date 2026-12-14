# Amazon Fake Review Detection Using Machine Learning

## Project Overview

Amazon Fake Review Detection is a machine learning-based application designed to identify whether product reviews are genuine or fake.

The project uses Natural Language Processing (NLP) concepts and machine learning algorithms to analyze review text and classify reviews into two categories:

- Genuine Review (OR)
- Fake Review (CG)

A Flask-based web application allows users to enter individual reviews or upload CSV files for bulk prediction.

## Objectives

- Analyze Amazon product reviews.
- Perform text preprocessing and cleaning.
- Extract meaningful features from review text.
- Train and evaluate machine learning models.
- Compare K-Nearest Neighbors and Decision Tree classifiers.
- Develop a web application for fake review detection.

## Technologies Used

- Python
- Machine Learning
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Flask
- HTML
- CSS
- Jupyter Notebook
- VS Code

## Dataset Information

The project uses a dataset containing 4,849 Amazon reviews.

| Description | Details |
|---|---|
| Total Reviews | 4,849 |
| Genuine Reviews | 2,425 |
| Fake Reviews | 2,424 |
| Product Categories | 7 |
| Classification | Binary |

## Machine Learning Algorithms

The following algorithms were implemented:

1. K-Nearest Neighbors (KNN)
2. Decision Tree Classifier

The dataset was divided using a stratified 70:30 train-test split. Five-fold stratified cross-validation and GridSearchCV were used for model evaluation and hyperparameter tuning.

## Model Performance

The tuned models achieved the following test results:

| Metric | KNN | Decision Tree |
|---|---:|---:|
| Accuracy | 66.19% | 67.84% |
| ROC-AUC | 0.7251 | 0.7323 |

The tuned Decision Tree model was selected as the final model because it achieved better accuracy and ROC-AUC than KNN.

## Project Structure

```text
Amazon_Fake_Review_Detection/
│
├── Dataset/
│   ├── fake_reviews_dataset_4849.csv
│   ├── cleaned_fake_reviews.csv
│   └── feature_engineered_reviews.csv
│
├── Models/
│   ├── best_model.pkl
│   ├── knn_model.pkl
│   ├── decision_tree_model.pkl
│   ├── feature_columns.pkl
│   └── category_encoder.pkl
│
├── Notebook/
│   └── Project_Notebook.ipynb
│
├── Source Code/
│   ├── app.py
│   ├── requirements.txt
│   ├── templates/
│   │   └── index.html
│   └── static/
│       └── style.css
│
├── Visualizations/
│
├── README.md
└── .gitignore
```

## Application Features

- Individual review prediction.
- Bulk review prediction through CSV upload.
- Text feature extraction.
- Fake and genuine review classification.
- Prediction results displayed through a Flask web interface.

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Amazon-Fake-Review-Detection.git
```

### 2. Navigate to the project directory

```bash
cd Amazon-Fake-Review-Detection
```

### 3. Install dependencies

```bash
pip install -r "Source Code/requirements.txt"
```

### 4. Run the Flask application

```bash
python "Source Code/app.py"
```

### 5. Open the application

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

## Future Enhancements

- Improve model accuracy using advanced NLP techniques.
- Experiment with TF-IDF and word embeddings.
- Implement deep learning models.
- Increase dataset size and diversity.
- Deploy the application on a cloud platform.

## Conclusion

This project demonstrates the application of machine learning techniques for detecting fake Amazon product reviews. It combines text preprocessing, feature engineering, model training, evaluation, and Flask-based deployment into an integrated application.

## Author

**Project:** Amazon Fake Review Detection Using Machine Learning

**Organization:** Free Internship

**Duration:** 19 Days

**Department:** Computer Engineering
**College:** Pimpri Chinchwad College of Engineering