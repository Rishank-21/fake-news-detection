"""
Dataset Diagnostic Script
This will help identify issues with your training data
"""

import pandas as pd
import numpy as np
from collections import Counter
import re

def analyze_dataset():
    print("=" * 70)
    print("FAKE NEWS DATASET DIAGNOSTIC")
    print("=" * 70)
    
    try:
        # Load datasets
        df_fake = pd.read_csv('dataset/Fake.csv')
        df_true = pd.read_csv('dataset/True.csv')
        
        print("\n1. BASIC STATISTICS")
        print("-" * 70)
        print(f"Fake news samples: {len(df_fake)}")
        print(f"Real news samples: {len(df_true)}")
        print(f"\nFake.csv columns: {list(df_fake.columns)}")
        print(f"True.csv columns: {list(df_true.columns)}")
        
        # Check text length distribution
        print("\n2. TEXT LENGTH ANALYSIS")
        print("-" * 70)
        
        fake_text_col = 'text' if 'text' in df_fake.columns else df_fake.columns[0]
        true_text_col = 'text' if 'text' in df_true.columns else df_true.columns[0]
        
        fake_lengths = df_fake[fake_text_col].fillna('').astype(str).str.len()
        true_lengths = df_true[true_text_col].fillna('').astype(str).str.len()
        
        print(f"Fake news - Avg length: {fake_lengths.mean():.0f} chars")
        print(f"Fake news - Min/Max: {fake_lengths.min()}/{fake_lengths.max()}")
        print(f"Real news - Avg length: {true_lengths.mean():.0f} chars")
        print(f"Real news - Min/Max: {true_lengths.min()}/{true_lengths.max()}")
        
        # Word count
        fake_words = df_fake[fake_text_col].fillna('').astype(str).str.split().str.len()
        true_words = df_true[true_text_col].fillna('').astype(str).str.split().str.len()
        
        print(f"\nFake news - Avg word count: {fake_words.mean():.0f}")
        print(f"Real news - Avg word count: {true_words.mean():.0f}")
        
        # Sample texts
        print("\n3. SAMPLE TEXTS")
        print("-" * 70)
        print("\nSample FAKE news (first 200 chars):")
        for i in range(min(3, len(df_fake))):
            text = str(df_fake[fake_text_col].iloc[i])[:200]
            print(f"  {i+1}. {text}...")
        
        print("\nSample REAL news (first 200 chars):")
        for i in range(min(3, len(df_true))):
            text = str(df_true[true_text_col].iloc[i])[:200]
            print(f"  {i+1}. {text}...")
        
        # Check for common distinguishing words
        print("\n4. WORD FREQUENCY ANALYSIS")
        print("-" * 70)
        
        def get_top_words(texts, n=20):
            all_words = []
            for text in texts:
                words = re.findall(r'\b[a-z]+\b', str(text).lower())
                all_words.extend(words)
            return Counter(all_words).most_common(n)
        
        fake_top = get_top_words(df_fake[fake_text_col])
        true_top = get_top_words(df_true[true_text_col])
        
        print("\nTop 20 words in FAKE news:")
        print([word for word, _ in fake_top])
        
        print("\nTop 20 words in REAL news:")
        print([word for word, _ in true_top])
        
        # Check for overlap
        fake_words_set = set([w for w, _ in fake_top])
        true_words_set = set([w for w, _ in true_top])
        overlap = fake_words_set & true_words_set
        print(f"\nWord overlap in top 20: {len(overlap)} words")
        print(f"Overlapping words: {overlap}")
        
        # Check if there are any subjects/categories
        print("\n5. SUBJECT/CATEGORY ANALYSIS")
        print("-" * 70)
        if 'subject' in df_fake.columns:
            print("\nFake news subjects:")
            print(df_fake['subject'].value_counts())
        
        if 'subject' in df_true.columns:
            print("\nReal news subjects:")
            print(df_true['subject'].value_counts())
        
        # Check dates if available
        if 'date' in df_fake.columns:
            print("\n6. DATE ANALYSIS")
            print("-" * 70)
            print("\nFake news date range:")
            try:
                fake_dates = pd.to_datetime(df_fake['date'], errors='coerce')
                print(f"From {fake_dates.min()} to {fake_dates.max()}")
            except:
                print("Could not parse dates")
        
        if 'date' in df_true.columns:
            print("\nReal news date range:")
            try:
                true_dates = pd.to_datetime(df_true['date'], errors='coerce')
                print(f"From {true_dates.min()} to {true_dates.max()}")
            except:
                print("Could not parse dates")
        
        # Check for potential data quality issues
        print("\n7. DATA QUALITY CHECKS")
        print("-" * 70)
        
        fake_null = df_fake[fake_text_col].isnull().sum()
        true_null = df_true[true_text_col].isnull().sum()
        
        print(f"Null/empty texts in Fake: {fake_null}")
        print(f"Null/empty texts in True: {true_null}")
        
        # Check for very short texts
        fake_short = (fake_lengths < 50).sum()
        true_short = (true_lengths < 50).sum()
        
        print(f"Very short texts (<50 chars) in Fake: {fake_short}")
        print(f"Very short texts (<50 chars) in True: {true_short}")
        
        # Check for duplicates
        fake_dupes = df_fake[fake_text_col].duplicated().sum()
        true_dupes = df_true[true_text_col].duplicated().sum()
        
        print(f"Duplicate texts in Fake: {fake_dupes}")
        print(f"Duplicate texts in True: {true_dupes}")
        
        print("\n" + "=" * 70)
        print("DIAGNOSTIC COMPLETE")
        print("=" * 70)
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: Could not find dataset files")
        print(f"Make sure 'dataset/Fake.csv' and 'dataset/True.csv' exist")
        print(f"Details: {str(e)}")
    except Exception as e:
        print(f"\n❌ Error analyzing dataset: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    analyze_dataset()