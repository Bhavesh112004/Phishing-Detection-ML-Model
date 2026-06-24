import joblib
import pandas as pd
import numpy as np

# Define the paths for the saved model and vectorizer
MODEL_PATH = "RF_phishing_model.joblib"
VECTORIZER_PATH = "tfidf_vectorizer.joblib"

def load_assets():
    """Loads the trained Random Forest model and the TF-IDF vectorizer."""
    try:
        clf = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        print("Model and vectorizer loaded successfully.")
        return clf, vectorizer
    except FileNotFoundError as e:
        print(f"Error: One or both files not found. Please run train_model.py first.")
        print(f"Missing file: {e.filename}")
        return None, None
    except Exception as e:
        print(f"An error occurred while loading assets: {e}")
        return None, None

def preprocess_and_predict(url: str, domain: str, clf, vectorizer) -> tuple[str, float, float]:
    """
    Preprocesses the input URL and Domain, and makes a prediction and returns 
    the prediction and probability scores.
    
    Returns: (prediction_label_str, prob_legitimate, prob_phishing)
    """
    if clf is None or vectorizer is None:
        return "Prediction failed: Model or vectorizer not loaded.", 0.0, 0.0

    # 1. Combine URL and Domain, just like in training
    input_combined = [url + " " + domain]

    # 2. Transform the combined string using the loaded vectorizer
    # NOTE: We use .transform(), NOT .fit_transform()
    X_test_tfidf = vectorizer.transform(input_combined)

    # 3. Make the prediction (class label)
    prediction = clf.predict(X_test_tfidf)[0]
    
    # 4. Get the prediction probabilities for both classes [0, 1]
    probabilities = clf.predict_proba(X_test_tfidf)[0]
    prob_legit = probabilities[0] # Probability of Legitimate (Label 0)
    prob_phish = probabilities[1] # Probability of Phishing (Label 1)


    # 5. Interpret and return the result
    result = "Phishing (Label: 1)" if prediction == 1 else "Legitimate (Label: 0)"

    return result, prob_legit, prob_phish

def main():
    # Load the necessary components
    clf, vectorizer = load_assets()

    if clf is None or vectorizer is None:
        return

    print("\n--- Testing Examples with Probabilities ---")

    # Example 1: Known Phishing Pattern (Look for common phishing signals)
    url1 = "https://paypal.com-secure-login.net/verify/id=12345"
    domain1 = "paypal.com-secure-login.net"
    
    result1, p0_1, p1_1 = preprocess_and_predict(url1, domain1, clf, vectorizer)
    print(f"Input 1:\nURL: {url1}\nDomain: {domain1}")
    print(f"Prediction: {result1}")
    print(f"Probability (Legitimate/0): {p0_1:.4f}")
    print(f"Probability (Phishing/1):   {p1_1:.4f}")

    print("-" * 30)

    # Example 2: Legitimate URL (Common benign signal)
    url2 = "https://www.google.com/search?q=machine+learning"
    domain2 = "www.google.com"

    result2, p0_2, p1_2 = preprocess_and_predict(url2, domain2, clf, vectorizer)
    print(f"Input 2:\nURL: {url2}\nDomain: {domain2}")
    print(f"Prediction: {result2}")
    print(f"Probability (Legitimate/0): {p0_2:.4f}")
    print(f"Probability (Phishing/1):   {p1_2:.4f}")

    print("-" * 30)
    
    # Example 3: A real-world phishing attempt (if known)
    url3 = "https://myaccount.appleid.apple.com.manage-settings.xyz/login.html"
    domain3 = "apple.com.manage-settings.xyz" # Note the deceptive subdomain pattern

    result3, p0_3, p1_3 = preprocess_and_predict(url3, domain3, clf, vectorizer)
    print(f"Input 3:\nURL: {url3}\nDomain: {domain3}")
    print(f"Prediction: {result3}")
    print(f"Probability (Legitimate/0): {p0_3:.4f}")
    print(f"Probability (Phishing/1):   {p1_3:.4f}")


if __name__ == "__main__":
    main()
