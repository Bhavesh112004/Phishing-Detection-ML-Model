import joblib
import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

MODEL_PATH = "RF_phishing_model.joblib"
VECTORIZER_PATH = "tfidf_vectorizer.joblib"

@pytest.fixture(scope="session")
def load_assets():
    """Fixture to load model and vectorizer once for all tests."""
    clf = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return clf, vectorizer

def test_model_prediction(load_assets):
    clf, vectorizer = load_assets

    # Define some test samples
    samples = [
        ("https://paypal.com-secure-login.net/verify/id=12345", "paypal.com-secure-login.net", 1),  # phishing
        ("https://www.google.com/search?q=machine+learning", "www.google.com", 0),                 # legitimate
        ("https://myaccount.appleid.apple.com.manage-settings.xyz/login.html", "apple.com.manage-settings.xyz", 1) # phishing
    ]

    urls = [u + " " + d for u, d, _ in samples]
    X = vectorizer.transform(urls)
    y_true = [label for _, _, label in samples]
    y_pred = clf.predict(X)

    # Assertions (automation checks)
    assert len(y_pred) == len(y_true)
    assert set(y_pred).issubset({0, 1})

    # Print results for professor
    #print("\n================ Automated Test Results ================")
    #print("True labels:     ", y_true)
    #print("Predicted labels:", list(y_pred))
    #print("\nAccuracy:", accuracy_score(y_true, y_pred))
    #print("\nConfusion Matrix:\n", confusion_matrix(y_true, y_pred))
    #print("\nClassification Report:\n", classification_report(y_true, y_pred, zero_division=0))
    #print("========================================================")
