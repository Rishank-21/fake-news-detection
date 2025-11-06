import pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np

def analyze_dataset():
    # Load datasets
    try:
        df_true = pd.read_csv('dataset/True.csv')
        df_fake = pd.read_csv('dataset/Fake.csv')
        
        print("Dataset Statistics:")
        print(f"True news samples: {len(df_true)}")
        print(f"Fake news samples: {len(df_fake)}")
        
        # Check for most common words in each category
        vectorizer = CountVectorizer(max_features=20)
        
        true_text = df_true['text'].fillna('')
        fake_text = df_fake['text'].fillna('')
        
        true_features = vectorizer.fit_transform(true_text)
        fake_features = vectorizer.fit_transform(fake_text)
        
        print("\nMost common words in true news:")
        print(dict(zip(vectorizer.get_feature_names_out(), 
                      true_features.sum(axis=0).A1)))
        
        print("\nMost common words in fake news:")
        print(dict(zip(vectorizer.get_feature_names_out(), 
                      fake_features.sum(axis=0).A1)))
        
    except Exception as e:
        print(f"Error analyzing dataset: {str(e)}")

if __name__ == "__main__":
    analyze_dataset()
