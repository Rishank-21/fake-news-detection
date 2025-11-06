
# Fake News Detection 
# Rishank Rawat | Gandhinagar University | AIML

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.calibration import CalibratedClassifierCV
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import time
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.joblib")
VECT_PATH = os.path.join(os.path.dirname(__file__), "vectorizer.joblib")

def download_nltk_resources():
    """Download required NLTK resources"""
    try:
        resources = ['punkt', 'stopwords', 'wordnet', 'omw-1.4']
        for resource in resources:
            try:
                if resource == 'punkt':
                    nltk.data.find('tokenizers/punkt')
                else:
                    nltk.data.find(f'corpora/{resource}')
            except LookupError:
                nltk.download(resource, quiet=True)
        print("✓ NLTK resources ready")
    except Exception as e:
        print(f"NLTK error: {str(e)}")

download_nltk_resources()

def clean_text(text):
    """Clean and normalize text"""
    text = str(text).lower()
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^a-z0-9\s\.,!?\'"-]', ' ', text)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_text(text):
    """Preprocess text with minimal stopword removal"""
    try:
        text = clean_text(text)
        try:
            tokens = word_tokenize(text)
        except:
            tokens = text.split()
        
        # Keep more words - only remove very common stopwords
        minimal_stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for'}
        lemmatizer = WordNetLemmatizer()
        
        tokens = [
            lemmatizer.lemmatize(token) 
            for token in tokens 
            if token not in minimal_stopwords and len(token) > 1
        ]
        
        return ' '.join(tokens)
    except Exception as e:
        return clean_text(text)

def load_and_prepare_data():
    """Load and prepare data with aggressive cleaning"""
    try:
        print("Loading datasets...")
        df_fake = pd.read_csv('dataset/Fake.csv')
        df_true = pd.read_csv('dataset/True.csv')
        
        print(f"Initial - Fake: {len(df_fake)}, Real: {len(df_true)}")
        
        # Combine title and text for both
        for df in [df_fake, df_true]:
            df['combined_text'] = (
                df['title'].fillna('').astype(str) + " " + 
                df['text'].fillna('').astype(str)
            )
        
        print("Cleaning data...")
        
        # CRITICAL: Remove duplicates BEFORE labeling
        print(f"Fake duplicates before: {df_fake['combined_text'].duplicated().sum()}")
        print(f"Real duplicates before: {df_true['combined_text'].duplicated().sum()}")
        
        df_fake = df_fake.drop_duplicates(subset=['combined_text']).copy()
        df_true = df_true.drop_duplicates(subset=['combined_text']).copy()
        
        print(f"After dedup - Fake: {len(df_fake)}, Real: {len(df_true)}")
        
        # Remove very short articles (likely incomplete)
        df_fake = df_fake[df_fake['combined_text'].str.split().str.len() >= 50].copy()
        df_true = df_true[df_true['combined_text'].str.split().str.len() >= 50].copy()
        
        print(f"After length filter - Fake: {len(df_fake)}, Real: {len(df_true)}")
        
        # Remove articles that are TOO similar in style (reduce bias)
        # Remove articles starting with news agency tags from REAL news
        # to reduce the model learning just the format
        real_with_tags = df_true['combined_text'].str.match(r'^[A-Z\s]+\([A-Za-z]+\)\s*-')
        fake_with_tags = df_fake['combined_text'].str.match(r'^[A-Z\s]+\([A-Za-z]+\)\s*-')
        
        print(f"Real news with Reuters/AP style tags: {real_with_tags.sum()}")
        print(f"Fake news with similar tags: {fake_with_tags.sum()}")
        
        # Balance the datasets
        min_samples = min(len(df_fake), len(df_true))
        # Use fewer samples for more balanced training
        target_samples = min(min_samples, 15000)
        
        print(f"\nBalancing to {target_samples} samples per class...")
        
        df_fake = df_fake.sample(n=target_samples, random_state=42).copy()
        df_true = df_true.sample(n=target_samples, random_state=42).copy()
        
        # Assign labels: 0 = REAL, 1 = FAKE
        df_fake['label'] = 1
        df_true['label'] = 0
        
        # Combine and shuffle thoroughly
        df = pd.concat([df_fake, df_true], ignore_index=True)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print("\nPreprocessing text (this may take a while)...")
        df['processed_text'] = df['combined_text'].apply(preprocess_text)
        
        # Remove any that became too short after preprocessing
        df = df[df['processed_text'].str.split().str.len() >= 20].copy()
        df = df.reset_index(drop=True)
        
        print(f"\n{'='*60}")
        print("FINAL DATASET")
        print(f"{'='*60}")
        print(f"REAL (0): {(df['label'] == 0).sum():,}")
        print(f"FAKE (1): {(df['label'] == 1).sum():,}")
        print(f"Total: {len(df):,}")
        print(f"Avg words per article: {df['processed_text'].str.split().str.len().mean():.0f}")
        print(f"{'='*60}\n")
        
        return df
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        raise

def delete_old_models():
    """Delete cached models"""
    if os.path.exists(MODEL_PATH):
        os.remove(MODEL_PATH)
    if os.path.exists(VECT_PATH):
        os.remove(VECT_PATH)
    print("✓ Cleared old models")

def train_model(df, save=True):
    """Train model with better parameters"""
    x = df['processed_text']
    y = df['label']
    
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training: {len(x_train):,} | Test: {len(x_test):,}")
    print(f"Train - REAL: {(y_train==0).sum():,} | FAKE: {(y_train==1).sum():,}")
    print(f"Test  - REAL: {(y_test==0).sum():,} | FAKE: {(y_test==1).sum():,}\n")
    
    # TF-IDF with better settings to reduce overfitting to style
    vectorizer = TfidfVectorizer(
        max_features=8000,      # Reduced to focus on more common patterns
        min_df=10,              # Ignore very rare words
        max_df=0.5,             # Ignore very common words (like "trump")
        ngram_range=(1, 2),     # Unigrams and bigrams
        sublinear_tf=True,      # Dampen term frequency
        strip_accents='unicode'
    )
    
    print("Vectorizing...")
    tfidf_train = vectorizer.fit_transform(x_train)
    tfidf_test = vectorizer.transform(x_test)
    
    print(f"✓ Vocabulary: {len(vectorizer.vocabulary_):,} features")
    print(f"✓ Matrix: {tfidf_train.shape}\n")
    
    # Simple Logistic Regression with calibration
    print("Training model...")
    base_model = LogisticRegression(
        C=0.8,                   # Slightly more regularization
        penalty='l2',
        solver='saga',
        max_iter=1000,
        class_weight='balanced', # Handle any remaining imbalance
        random_state=42,
        n_jobs=-1
    )
    
    # Calibrate for better probability estimates
    model = CalibratedClassifierCV(
        base_model,
        method='sigmoid',
        cv=5,
        n_jobs=-1
    )
    
    t0 = time.time()
    model.fit(tfidf_train, y_train)
    print(f"✓ Trained in {time.time()-t0:.1f}s\n")
    
    # Evaluate
    y_pred = model.predict(tfidf_test)
    y_proba = model.predict_proba(tfidf_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    
    # Check diversity
    unique_preds = np.unique(y_pred)
    pred_counts = pd.Series(y_pred).value_counts()
    
    print(f"{'='*60}")
    print(f"PREDICTION DISTRIBUTION ON TEST SET")
    print(f"{'='*60}")
    print(f"Predicted REAL (0): {(y_pred==0).sum():,}")
    print(f"Predicted FAKE (1): {(y_pred==1).sum():,}")
    
    if len(unique_preds) == 1:
        print("\n⚠️  WARNING: Only predicting ONE class!")
        print(f"   This model is broken - always predicts: {unique_preds[0]}\n")
    else:
        print(f"✓ Both classes predicted\n")
    
    print(f"{'='*60}")
    print(f"ACCURACY: {accuracy*100:.2f}%")
    print(f"{'='*60}\n")
    
    print("CLASSIFICATION REPORT:")
    print(classification_report(
        y_test, y_pred,
        target_names=['REAL', 'FAKE'],
        digits=3
    ))
    
    print("\nCONFUSION MATRIX:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"                Predicted REAL  Predicted FAKE")
    print(f"Actual REAL     {cm[0][0]:14d}  {cm[0][1]:14d}")
    print(f"Actual FAKE     {cm[1][0]:14d}  {cm[1][1]:14d}")
    
    # Calculate per-class accuracy
    real_accuracy = cm[0][0] / (cm[0][0] + cm[0][1])
    fake_accuracy = cm[1][1] / (cm[1][0] + cm[1][1])
    print(f"\nPer-class accuracy:")
    print(f"  REAL: {real_accuracy*100:.1f}%")
    print(f"  FAKE: {fake_accuracy*100:.1f}%")
    
    if abs(real_accuracy - fake_accuracy) > 0.15:
        print(f"  ⚠️  Model is biased toward one class!")
    
    # Cross-validation
    print("\n" + "="*60)
    print("Cross-validation (5-fold)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, tfidf_train, y_train, cv=skf, n_jobs=-1)
    print(f"CV scores: {[f'{s:.3f}' for s in cv_scores]}")
    print(f"Mean: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")
    print("="*60 + "\n")
    
    # Save
    if save:
        try:
            joblib.dump(model, MODEL_PATH)
            joblib.dump(vectorizer, VECT_PATH)
            print(f"✓ Model saved")
        except Exception as e:
            print(f"⚠️  Save failed: {e}")
    
    return model, vectorizer, accuracy

def load_trained_model():
    """Load cached model"""
    if os.path.exists(MODEL_PATH) and os.path.exists(VECT_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            vectorizer = joblib.load(VECT_PATH)
            print("✓ Loaded cached model")
            return model, vectorizer
        except Exception as e:
            print(f"Failed to load: {e}")
    return None

def predict_news(text, model, vectorizer, apply_heuristics=False):
    """
    Predict if news is real or fake
    Returns: (prediction_str, confidence, info_dict)
    """
    processed = preprocess_text(text)
    
    if not processed or len(processed) < 10:
        return "UNCERTAIN", 0.0, {
            'error': 'Text too short after preprocessing',
            'processed_text': processed,
            'proba': {'REAL': 0.5, 'FAKE': 0.5}
        }
    
    # Vectorize
    vector = vectorizer.transform([processed])
    
    if vector.nnz == 0:
        return "UNCERTAIN", 0.0, {
            'error': 'No recognizable words found',
            'processed_text': processed,
            'proba': {'REAL': 0.5, 'FAKE': 0.5}
        }
    
    # Predict
    pred_num = model.predict(vector)[0]
    pred_proba = model.predict_proba(vector)[0]
    
    pred_str = "FAKE" if pred_num == 1 else "REAL"
    confidence = float(pred_proba[pred_num])
    
    # Build info
    info = {
        'processed_text': processed,
        'prediction_numeric': int(pred_num),
        'proba': {
            'REAL': float(pred_proba[0]),
            'FAKE': float(pred_proba[1])
        },
        'confidence': confidence,
        'nnz': int(vector.nnz),
        'word_count': len(text.split()),
        'processed_word_count': len(processed.split())
    }
    
    # Vocab hits
    try:
        vocab = vectorizer.vocabulary_
        tokens = processed.split()
        info['vocab_hits'] = [t for t in tokens if t in vocab]
    except:
        info['vocab_hits'] = []
    
    # Top features
    try:
        feature_names = vectorizer.get_feature_names_out()
        array = vector.toarray()[0]
        nz_idx = array.nonzero()[0]
        top = [(feature_names[i], array[i]) for i in nz_idx]
        top.sort(key=lambda x: abs(x[1]), reverse=True)
        info['top_features'] = [f for f, _ in top[:10]]
    except:
        info['top_features'] = []
    
    # Warning for short texts
    if info['word_count'] < 30:
        margin = abs(pred_proba[0] - pred_proba[1])
        info['short_text_warning'] = True
        info['margin'] = margin
        
        # If it's a close call on short text, be more conservative
        if margin < 0.25:
            info['low_confidence_reason'] = 'Short text with close probabilities'
    
    return pred_str, confidence, info

if __name__ == "__main__":
    print("\n" + "="*70)
    print("FAKE NEWS DETECTION - IMPROVED VERSION")
    print("="*70 + "\n")
    
    delete_old_models()
    
    df = load_and_prepare_data()
    
    model, vectorizer, accuracy = train_model(df)
    
    print("\n" + "="*70)
    print("TESTING WITH SAMPLE INPUTS")
    print("="*70 + "\n")
    
    test_cases = [
        "Donald Trump is the president of United States",
        "India won the ICC Women's Cricket World Cup 2025",
        "Scientists discover aliens living on Mars",
        "WASHINGTON (Reuters) - The government announced new policies today",
        "You won't believe what this celebrity did! Click here now!",
        "ISRO successfully launched a satellite into orbit yesterday",
        "Narendra Modi is the Prime Minister of India",
    ]
    
    for i, text in enumerate(test_cases, 1):
        print(f"{i}. {text}")
        pred, conf, info = predict_news(text, model, vectorizer)
        
        emoji = "🚨" if pred == "FAKE" else "✅"
        print(f"   {emoji} {pred} ({conf:.1%})")
        print(f"   REAL: {info['proba']['REAL']:.1%} | FAKE: {info['proba']['FAKE']:.1%}")
        
        if 'short_text_warning' in info:
            print(f"   ⚠️  Short text - lower reliability (margin: {info['margin']:.2f})")
        print()
    
    print("="*70)
    print("INTERACTIVE MODE (type 'quit' to exit)")
    print("="*70 + "\n")
    
    while True:
        user_input = input(">> ")
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
        if not user_input.strip():
            continue
        
        pred, conf, info = predict_news(user_input, model, vectorizer)
        emoji = "🚨" if pred == "FAKE" else "✅"
        
        print(f"\n{emoji} {pred} (Confidence: {conf:.1%})")
        print(f"REAL: {info['proba']['REAL']:.1%} | FAKE: {info['proba']['FAKE']:.1%}")
        
        if 'short_text_warning' in info:
            print(f"⚠️  Note: Short text - predictions may be less reliable")
        if 'low_confidence_reason' in info:
            print(f"⚠️  {info['low_confidence_reason']}")
        print()