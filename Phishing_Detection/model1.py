###############################################################################
#                           Required packages
###############################################################################
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

import joblib

###########################################################################################
# File Paths
###########################################################################################
INPUT_PATH = "PhiUSIIL_Phishing_URL_Dataset.csv"
MODEL_PATH = "RF_phishing_model.joblib"
VECTORIZER_PATH = "tfidf_vectorizer.joblib"

###############################################################################
# Utility Functions
###############################################################################
def cleaning_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the DataFrame by dropping unnecessary columns and handling nulls."""
    columns_to_drop = ['FILENAME', 'Title', 'Content']
    df.drop(columns=[col for col in columns_to_drop if col in df.columns], inplace=True)

    if 'URL' in df.columns:
        df['URL'] = df['URL'].fillna('')
    if 'Domain' in df.columns:
        df['Domain'] = df['Domain'].fillna('')

    print("\nNull values after cleaning:")
    print(df.isnull().sum().sort_values(ascending=False).head())
    return df

def extract_features_labels(df: pd.DataFrame):
    """Extract features (X) and labels (y)."""
    X = df.drop(columns=['label'])
    y = df['label']
    return X, y

def split_dataset(features: pd.DataFrame, labels: pd.Series, train_percentage: float = 0.8, random_state: int = 42):
    """Split dataset into train/test sets with stratification."""
    return train_test_split(
        features, labels,
        train_size=train_percentage,
        random_state=random_state,
        stratify=labels
    )

def trained_model(X_train_tfidf, y_train: pd.Series):
    """Train RandomForestClassifier."""
    clf = RandomForestClassifier(
        n_estimators=200,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        max_depth=20
    )
    print("\nStarting model training...")
    clf.fit(X_train_tfidf, y_train)
    print("Model training complete.")
    return clf

def plot_feature_importance(clf, vectorizer, top_n=20):
    """Plot and save top N feature importances from RandomForest."""
    feature_names = vectorizer.get_feature_names_out()
    importances = clf.feature_importances_

    indices = importances.argsort()[-top_n:][::-1]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]

    plt.figure(figsize=(10, 6))
    sns.barplot(x=top_importances, y=top_features, palette="viridis")
    plt.title(f"Top {top_n} Important Features (RandomForest)")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature (n-grams)")
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    plt.close()
    print(f"\nFeature importance plot saved as 'feature_importance.png'")

###############################################################################
# Main
###############################################################################
def main():
    # 1) Load CSV
    try:
        df = pd.read_csv(INPUT_PATH)
    except FileNotFoundError:
        print(f"ERROR: File not found at {INPUT_PATH}.")
        return

    # Print basic dataset info
    print("\n================ Dataset Information ================")
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    if 'label' in df.columns:
        print("\nLabel distribution:\n", df['label'].value_counts())
    print("=====================================================")

    # 2) Clean data
    df = cleaning_data(df)

    # 3) Extract features and labels
    features, labels = extract_features_labels(df)

    # 4) Split data
    x_train, x_test, y_train, y_test = split_dataset(features, labels)

    # 5) Combine URL and Domain
    if 'URL' not in x_train.columns or 'Domain' not in x_train.columns:
        print("ERROR: 'URL' or 'Domain' column missing after cleaning.")
        return
    x_train_combined = x_train['URL'] + " " + x_train['Domain']
    x_test_combined  = x_test['URL'] + " " + x_test['Domain']

    # 6) Vectorize
    vectorizer = TfidfVectorizer(
        analyzer='char',
        ngram_range=(3, 5),
        max_features=5000
    )
    X_train_tfidf = vectorizer.fit_transform(x_train_combined)
    X_test_tfidf  = vectorizer.transform(x_test_combined)

    print(f"\nTraining set size: {X_train_tfidf.shape[0]} rows, {X_train_tfidf.shape[1]} features")

    # 7) Train model
    clf = trained_model(X_train_tfidf, y_train)

    # 8) Predict
    y_pred = clf.predict(X_test_tfidf)

    # 9) Evaluate
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print("\n================== Model Evaluation ==================")
    print(f"Accuracy: {acc:.4f}")
    print("\nConfusion Matrix:\n", cm)
    print("\nClassification Report:\n", report)
    print("======================================================")

    # 10) Save model and vectorizer
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Vectorizer saved to {VECTORIZER_PATH}")

    # 11) Plot feature importance
    plot_feature_importance(clf, vectorizer, top_n=20)

if __name__ == "__main__":
    main()
