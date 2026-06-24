###############################################################################
#       Required packages
##############################################################################
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

###########################################################################################
# File Paths
###########################################################################################
INPUT_PATH = "PhiUSIIL_Phishing_URL_Dataset.csv"           
MODEL_PATH = "RF_URL_numeric_pipeline_pickle_safe.joblib" 

###############################################################################
# Top-level function for combining URL + Domain
###############################################################################
def combine_url_domain(X):
    return X['URL'] + " " + X['Domain']

###############################################################################
# Custom Transformer for Numeric URL Features
###############################################################################
class URLFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        urls = X['URL'].astype(str)
        features = pd.DataFrame()
        features['URLLength'] = urls.apply(len)
        features['NumDigits'] = urls.apply(lambda x: sum(c.isdigit() for c in x))
        features['NumSpecialChars'] = urls.apply(lambda x: sum(c in "-_?=@&%$" for c in x))
        features['HasHTTPS'] = urls.apply(lambda x: 1 if x.startswith('https') else 0)
        features['NumDots'] = urls.apply(lambda x: x.count('.'))
        return features.values  # Must return ndarray for FeatureUnion

###############################################################################
# Data Cleaning
###############################################################################
def cleaning_data(df):
    df = df.drop(columns=[c for c in ['FILENAME', 'Title'] if c in df.columns], errors='ignore')
    df['URL'] = df['URL'].fillna('')
    df['Domain'] = df['Domain'].fillna('')
    return df

###############################################################################
# Feature Extraction
###############################################################################
def extract_features_labels(df):
    X = df[['URL', 'Domain']]
    y = df['label']
    return X, y

###############################################################################
# Split Data
###############################################################################
def split_dataset(features, labels, train_percentage=0.8, random_state=42):
    return train_test_split(features, labels, train_size=train_percentage, random_state=random_state)

###############################################################################
# Main Function
###############################################################################
def main():
    # 1) Load CSV
    df = pd.read_csv(INPUT_PATH)

    # 2) Clean data
    df = cleaning_data(df)

    # 3) Extract features & labels
    features, labels = extract_features_labels(df)
    print("Label counts:\n", labels.value_counts())

    # 4) Split dataset
    x_train, x_test, y_train, y_test = split_dataset(features, labels)

    # 5) Build pipeline with FeatureUnion (pickle-safe)
    pipeline = Pipeline([
        ('features', FeatureUnion([
            # Text pipeline
            ('text', Pipeline([
                ('selector', FunctionTransformer(combine_url_domain, validate=False)),
                ('tfidf', TfidfVectorizer(analyzer='char', ngram_range=(3,5), max_features=5000))
            ])),
            # Numeric features pipeline
            ('numeric', URLFeatures())
        ])),
        ('clf', RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42))
    ])

    # 6) Train
    pipeline.fit(x_train, y_train)

    # 7) Predict & evaluate
    y_pred = pipeline.predict(x_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print("\nAccuracy:", round(acc,4))
    print("Confusion Matrix:\n", cm)

    # 8) Save pipeline (pickle-safe)
    joblib.dump(pipeline, MODEL_PATH)
    print("\n✅ URL + numeric model saved as:", MODEL_PATH)

###############################################################################
# Run
###############################################################################
if __name__ == "__main__":
    main()
