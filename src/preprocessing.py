"""
==============================================
NLP Preprocessing Pipeline
==============================================
Comprehensive text preprocessing for news articles.
Includes: lowercase, URL removal, HTML removal,
punctuation removal, stopword removal, lemmatization,
and tokenization.
==============================================
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np

# Download required NLTK resources
def download_nltk_resources():
    """Download all required NLTK data packages."""
    resources = ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception as e:
            print(f"Warning: Could not download {resource}: {e}")

# Initialize on import
download_nltk_resources()


class TextPreprocessor:
    """
    Production-grade NLP text preprocessing pipeline.
    
    Applies the following transformations in order:
    1. Lowercase conversion
    2. URL removal
    3. HTML tag removal
    4. Email removal
    5. Punctuation removal
    6. Special character removal
    7. Number removal (optional)
    8. Extra whitespace removal
    9. Stopword removal
    10. Lemmatization
    """
    
    def __init__(self, remove_numbers=True, min_word_length=2):
        self.remove_numbers = remove_numbers
        self.min_word_length = min_word_length
        self.lemmatizer = WordNetLemmatizer()
        
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords', quiet=True)
            self.stop_words = set(stopwords.words('english'))
        
        # Add custom stop words specific to news articles
        custom_stops = {
            'said', 'would', 'could', 'also', 'one', 'two',
            'reuters', 'ap', 'afp', 'getty', 'image', 'photo',
            'new', 'like', 'get', 'make', 'know', 'think',
            'say', 'go', 'come', 'take', 'see', 'want',
            'look', 'use', 'find', 'give', 'tell', 'may',
            'still', 'let', 'even', 'much', 'way'
        }
        self.stop_words.update(custom_stops)
    
    def to_lowercase(self, text):
        """Convert text to lowercase."""
        return text.lower()
    
    def remove_urls(self, text):
        """Remove URLs from text."""
        url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|'
            r'(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        )
        text = url_pattern.sub('', text)
        text = re.sub(r'www\.\S+', '', text)
        return text
    
    def remove_html(self, text):
        """Remove HTML tags from text."""
        try:
            soup = BeautifulSoup(text, 'html.parser')
            text = soup.get_text(separator=' ')
        except Exception:
            text = re.sub(r'<[^>]+>', '', text)
        return text
    
    def remove_emails(self, text):
        """Remove email addresses from text."""
        return re.sub(r'\S+@\S+', '', text)
    
    def remove_punctuation(self, text):
        """Remove punctuation from text."""
        translator = str.maketrans('', '', string.punctuation)
        return text.translate(translator)
    
    def remove_special_characters(self, text):
        """Remove special characters, keeping only alphanumeric and spaces."""
        return re.sub(r'[^a-zA-Z0-9\s]', '', text)
    
    def remove_numbers_from_text(self, text):
        """Remove numeric characters from text."""
        return re.sub(r'\d+', '', text)
    
    def remove_extra_whitespace(self, text):
        """Remove extra whitespace and normalize spacing."""
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def remove_stopwords(self, text):
        """Remove stopwords from text."""
        try:
            words = word_tokenize(text)
        except LookupError:
            words = text.split()
        filtered = [w for w in words if w not in self.stop_words]
        return ' '.join(filtered)
    
    def lemmatize_text(self, text):
        """Apply lemmatization to text."""
        try:
            words = word_tokenize(text)
        except LookupError:
            words = text.split()
        lemmatized = [self.lemmatizer.lemmatize(w) for w in words]
        return ' '.join(lemmatized)
    
    def filter_short_words(self, text):
        """Remove words shorter than min_word_length."""
        words = text.split()
        filtered = [w for w in words if len(w) >= self.min_word_length]
        return ' '.join(filtered)
    
    def preprocess(self, text):
        """
        Apply the full preprocessing pipeline to a single text string.
        
        Parameters:
            text (str): Raw input text
            
        Returns:
            str: Cleaned and preprocessed text
        """
        if not isinstance(text, str) or len(text.strip()) == 0:
            return ""
        
        # Pipeline execution order
        text = self.to_lowercase(text)
        text = self.remove_urls(text)
        text = self.remove_html(text)
        text = self.remove_emails(text)
        text = self.remove_punctuation(text)
        text = self.remove_special_characters(text)
        
        if self.remove_numbers:
            text = self.remove_numbers_from_text(text)
        
        text = self.remove_extra_whitespace(text)
        text = self.remove_stopwords(text)
        text = self.lemmatize_text(text)
        text = self.filter_short_words(text)
        text = self.remove_extra_whitespace(text)
        
        return text
    
    def preprocess_dataframe(self, df, text_column='text', new_column='cleaned_text'):
        """
        Apply preprocessing to an entire DataFrame column.
        
        Parameters:
            df (pd.DataFrame): Input DataFrame
            text_column (str): Name of the column containing raw text
            new_column (str): Name of the new column for cleaned text
            
        Returns:
            pd.DataFrame: DataFrame with added cleaned text column
        """
        from tqdm import tqdm
        tqdm.pandas(desc="Preprocessing text")
        df[new_column] = df[text_column].progress_apply(self.preprocess)
        return df


def load_and_prepare_dataset(fake_path='data/Fake.csv', true_path='data/True.csv'):
    """
    Load Fake.csv and True.csv, label them, merge, and shuffle.
    
    Parameters:
        fake_path (str): Path to Fake.csv
        true_path (str): Path to True.csv
        
    Returns:
        pd.DataFrame: Merged and shuffled DataFrame with 'label' column
    """
    # Load datasets
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)
    
    # Add labels: Fake = 0, Real = 1
    fake_df['label'] = 0
    true_df['label'] = 1
    
    # Combine title and text for richer features
    fake_df['full_text'] = fake_df['title'].astype(str) + ' ' + fake_df['text'].astype(str)
    true_df['full_text'] = true_df['title'].astype(str) + ' ' + true_df['text'].astype(str)
    
    # Merge datasets
    df = pd.concat([fake_df, true_df], axis=0, ignore_index=True)
    
    # Shuffle the dataset thoroughly
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"✅ Dataset loaded successfully!")
    print(f"   Total articles: {len(df):,}")
    print(f"   Fake articles:  {len(fake_df):,}")
    print(f"   Real articles:  {len(true_df):,}")
    print(f"   Columns: {list(df.columns)}")
    
    return df


def analyze_dataset(df):
    """
    Perform comprehensive dataset analysis.
    
    Returns:
        dict: Analysis results containing various statistics
    """
    analysis = {}
    
    # Basic shape
    analysis['shape'] = df.shape
    analysis['columns'] = list(df.columns)
    
    # Missing values
    analysis['missing_values'] = df.isnull().sum().to_dict()
    analysis['missing_percentage'] = (df.isnull().sum() / len(df) * 100).to_dict()
    
    # Duplicates
    analysis['total_duplicates'] = df.duplicated().sum()
    if 'text' in df.columns:
        analysis['text_duplicates'] = df.duplicated(subset=['text']).sum()
    
    # Class distribution
    analysis['class_distribution'] = df['label'].value_counts().to_dict()
    analysis['class_percentage'] = (df['label'].value_counts(normalize=True) * 100).to_dict()
    
    # Subject distribution (if available)
    if 'subject' in df.columns:
        analysis['subject_distribution'] = df['subject'].value_counts().to_dict()
    
    # Article length analysis
    text_col = 'full_text' if 'full_text' in df.columns else 'text'
    if text_col in df.columns:
        df['article_length'] = df[text_col].astype(str).apply(len)
        df['word_count'] = df[text_col].astype(str).apply(lambda x: len(x.split()))
        
        analysis['article_length_stats'] = {
            'mean': df['article_length'].mean(),
            'median': df['article_length'].median(),
            'min': df['article_length'].min(),
            'max': df['article_length'].max(),
            'std': df['article_length'].std()
        }
        analysis['word_count_stats'] = {
            'mean': df['word_count'].mean(),
            'median': df['word_count'].median(),
            'min': df['word_count'].min(),
            'max': df['word_count'].max(),
            'std': df['word_count'].std()
        }
    
    # Print summary
    print("\n" + "=" * 60)
    print("📊 DATASET ANALYSIS SUMMARY")
    print("=" * 60)
    print(f"\n📝 Shape: {analysis['shape']}")
    print(f"\n❌ Missing Values:")
    for col, val in analysis['missing_values'].items():
        if val > 0:
            print(f"   {col}: {val} ({analysis['missing_percentage'][col]:.2f}%)")
    if all(v == 0 for v in analysis['missing_values'].values()):
        print("   None — Dataset is complete!")
    print(f"\n🔄 Duplicates: {analysis['total_duplicates']}")
    print(f"\n📈 Class Distribution:")
    for label, count in analysis['class_distribution'].items():
        label_name = "Real" if label == 1 else "Fake"
        print(f"   {label_name} ({label}): {count:,} ({analysis['class_percentage'][label]:.1f}%)")
    
    if 'article_length_stats' in analysis:
        print(f"\n📏 Article Length (chars):")
        stats = analysis['article_length_stats']
        print(f"   Mean: {stats['mean']:.0f} | Median: {stats['median']:.0f}")
        print(f"   Min: {stats['min']} | Max: {stats['max']}")
    
    print("=" * 60)
    
    return analysis
