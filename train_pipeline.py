"""
==========================================================================
🚀 AI-Powered Fake News Detection — Complete Training Pipeline
==========================================================================
This script executes the full training pipeline:
  Phase 1: Dataset Analysis
  Phase 2: NLP Preprocessing
  Phase 3: Text Vectorization
  Phase 4: Model Development (ANN, SimpleRNN, LSTM)
  Phase 5: Model Comparison
  Phase 6: Save all artifacts for Streamlit deployment

Usage:
    python train_pipeline.py

Prerequisites:
    - Place Fake.csv and True.csv in the data/ directory
    - Install requirements: pip install -r requirements.txt
==========================================================================
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
import joblib

# Import custom modules
from src.preprocessing import TextPreprocessor, load_and_prepare_dataset, analyze_dataset
from src.model_builder import (
    build_ann_model, build_simplernn_model, build_lstm_model,
    get_training_callbacks, print_model_comparison_table
)
from src.evaluation import (
    evaluate_model, plot_confusion_matrix, plot_roc_curve,
    plot_training_history, create_comparison_table,
    plot_comparison_chart, save_results
)


# ============================================================
# Configuration
# ============================================================
CONFIG = {
    'data': {
        'fake_path': 'data/Fake.csv',
        'true_path': 'data/True.csv',
    },
    'preprocessing': {
        'remove_numbers': True,
        'min_word_length': 2,
    },
    'vectorization': {
        'max_vocab_size': 50000,
        'max_sequence_length': 300,
        'embedding_dim': 128,
        'oov_token': '<OOV>',
    },
    'training': {
        'test_size': 0.2,
        'val_size': 0.1,
        'batch_size': 64,
        'epochs': 20,
        'random_state': 42,
    },
    'output': {
        'models_dir': 'models',
        'results_dir': 'results',
    }
}


def banner(text, char="=", width=70):
    """Print a formatted banner."""
    print(f"\n{char * width}")
    print(f"  {text}")
    print(f"{char * width}\n")


# ============================================================
# PHASE 1: Dataset Analysis
# ============================================================
def phase1_dataset_analysis():
    banner("📊 PHASE 1 — DATASET ANALYSIS")
    
    # Load dataset
    df = load_and_prepare_dataset(
        CONFIG['data']['fake_path'],
        CONFIG['data']['true_path']
    )
    
    # Comprehensive analysis
    analysis = analyze_dataset(df)
    
    # Save analysis results
    os.makedirs(CONFIG['output']['results_dir'], exist_ok=True)
    
    # --- Visualization 1: Class Distribution ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    labels_map = {0: 'Fake News', 1: 'Real News'}
    colors = ['#FF6B6B', '#4ECDC4']
    
    # Bar chart
    class_counts = df['label'].value_counts()
    bars = axes[0].bar(
        [labels_map[i] for i in class_counts.index],
        class_counts.values,
        color=colors, edgecolor='white', linewidth=1.5
    )
    for bar, count in zip(bars, class_counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 100,
                     f'{count:,}', ha='center', va='bottom', fontweight='bold', fontsize=13)
    axes[0].set_title('Class Distribution', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].grid(axis='y', alpha=0.3)
    
    # Pie chart
    axes[1].pie(
        class_counts.values,
        labels=[labels_map[i] for i in class_counts.index],
        colors=colors, autopct='%1.1f%%',
        startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'},
        explode=(0.05, 0.05), shadow=True
    )
    axes[1].set_title('Class Proportion', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{CONFIG['output']['results_dir']}/class_distribution.png",
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    # --- Visualization 2: Subject Distribution ---
    if 'subject' in df.columns:
        fig, ax = plt.subplots(figsize=(12, 6))
        subject_counts = df.groupby(['subject', 'label']).size().unstack(fill_value=0)
        subject_counts.plot(kind='bar', ax=ax, color=colors, edgecolor='white')
        ax.set_title('Subject Distribution by Class', fontsize=14, fontweight='bold')
        ax.set_xlabel('Subject', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.legend(['Fake', 'Real'], fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f"{CONFIG['output']['results_dir']}/subject_distribution.png",
                    dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
    
    # --- Visualization 3: Article Length Distribution ---
    text_col = 'full_text' if 'full_text' in df.columns else 'text'
    df['word_count'] = df[text_col].astype(str).apply(lambda x: len(x.split()))
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    
    for label, color, name in [(0, '#FF6B6B', 'Fake'), (1, '#4ECDC4', 'Real')]:
        subset = df[df['label'] == label]['word_count']
        axes[0].hist(subset, bins=50, alpha=0.6, color=color, label=name, edgecolor='white')
    axes[0].set_title('Word Count Distribution', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Word Count', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(alpha=0.3)
    
    # Box plot
    df_plot = df[['label', 'word_count']].copy()
    df_plot['label'] = df_plot['label'].map({0: 'Fake', 1: 'Real'})
    sns.boxplot(data=df_plot, x='label', y='word_count', ax=axes[1],
                palette={'Fake': '#FF6B6B', 'Real': '#4ECDC4'})
    axes[1].set_title('Word Count by Class', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Class', fontsize=12)
    axes[1].set_ylabel('Word Count', fontsize=12)
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{CONFIG['output']['results_dir']}/article_length.png",
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    # Save analysis as JSON
    serializable_analysis = {}
    for k, v in analysis.items():
        if isinstance(v, (dict, list, str, int, float)):
            serializable_analysis[k] = v
        elif isinstance(v, tuple):
            serializable_analysis[k] = list(v)
        else:
            serializable_analysis[k] = str(v)
    
    with open(f"{CONFIG['output']['results_dir']}/dataset_analysis.json", 'w') as f:
        json.dump(serializable_analysis, f, indent=2, default=str)
    
    print("\n✅ Phase 1 complete — Analysis and visualizations saved.")
    return df, analysis


# ============================================================
# PHASE 2: NLP Preprocessing
# ============================================================
def phase2_preprocessing(df):
    banner("🔧 PHASE 2 — NLP PREPROCESSING")
    
    preprocessor = TextPreprocessor(
        remove_numbers=CONFIG['preprocessing']['remove_numbers'],
        min_word_length=CONFIG['preprocessing']['min_word_length']
    )
    
    # Use full_text (title + text) for richer features
    text_col = 'full_text' if 'full_text' in df.columns else 'text'
    
    print(f"📝 Preprocessing {len(df):,} articles from column '{text_col}'...")
    print("   This may take a few minutes...\n")
    
    df = preprocessor.preprocess_dataframe(df, text_column=text_col, new_column='cleaned_text')
    
    # Remove empty cleaned text
    original_len = len(df)
    df = df[df['cleaned_text'].str.len() > 10].reset_index(drop=True)
    removed = original_len - len(df)
    
    if removed > 0:
        print(f"\n⚠️  Removed {removed} articles with insufficient text after cleaning.")
    
    # Show sample
    print("\n📋 Sample Preprocessed Text:")
    print("-" * 60)
    for i in range(min(3, len(df))):
        original = df.iloc[i][text_col][:100]
        cleaned = df.iloc[i]['cleaned_text'][:100]
        print(f"  Original: {original}...")
        print(f"  Cleaned:  {cleaned}...")
        print()
    
    # Word frequency analysis
    all_words = ' '.join(df['cleaned_text']).split()
    word_freq = Counter(all_words)
    
    print(f"\n📊 Vocabulary Statistics:")
    print(f"   Total words: {len(all_words):,}")
    print(f"   Unique words: {len(word_freq):,}")
    print(f"   Top 10 words: {word_freq.most_common(10)}")
    
    # Save word frequency for word cloud
    top_words = dict(word_freq.most_common(200))
    with open(f"{CONFIG['output']['results_dir']}/word_frequencies.json", 'w') as f:
        json.dump(top_words, f, indent=2)
    
    # Save word frequencies by class
    for label, name in [(0, 'fake'), (1, 'real')]:
        class_words = ' '.join(df[df['label'] == label]['cleaned_text']).split()
        class_freq = dict(Counter(class_words).most_common(100))
        with open(f"{CONFIG['output']['results_dir']}/word_freq_{name}.json", 'w') as f:
            json.dump(class_freq, f, indent=2)
    
    print("\n✅ Phase 2 complete — Preprocessing done.")
    return df


# ============================================================
# PHASE 3: Text Vectorization
# ============================================================
def phase3_vectorization(df):
    banner("📐 PHASE 3 — TEXT VECTORIZATION")
    
    texts = df['cleaned_text'].values
    labels = df['label'].values
    
    # Initialize tokenizer
    tokenizer = Tokenizer(
        num_words=CONFIG['vectorization']['max_vocab_size'],
        oov_token=CONFIG['vectorization']['oov_token']
    )
    
    # Fit tokenizer on all text
    print("📚 Building vocabulary...")
    tokenizer.fit_on_texts(texts)
    
    vocab_size = min(len(tokenizer.word_index) + 1, CONFIG['vectorization']['max_vocab_size'])
    print(f"   Vocabulary size: {vocab_size:,}")
    print(f"   Max vocab limit: {CONFIG['vectorization']['max_vocab_size']:,}")
    
    # Convert texts to sequences
    print("\n🔢 Converting text to sequences...")
    sequences = tokenizer.texts_to_sequences(texts)
    
    # Analyze sequence lengths
    seq_lengths = [len(seq) for seq in sequences]
    print(f"\n📏 Sequence Length Analysis:")
    print(f"   Mean length:   {np.mean(seq_lengths):.0f}")
    print(f"   Median length: {np.median(seq_lengths):.0f}")
    print(f"   Max length:    {max(seq_lengths)}")
    print(f"   95th percentile: {np.percentile(seq_lengths, 95):.0f}")
    print(f"   Using max_length: {CONFIG['vectorization']['max_sequence_length']}")
    
    # Pad sequences
    print("\n📐 Padding sequences...")
    X = pad_sequences(
        sequences,
        maxlen=CONFIG['vectorization']['max_sequence_length'],
        padding='post',
        truncating='post'
    )
    
    print(f"   Padded shape: {X.shape}")
    
    # Save tokenizer
    os.makedirs(CONFIG['output']['models_dir'], exist_ok=True)
    tokenizer_path = os.path.join(CONFIG['output']['models_dir'], 'tokenizer.pkl')
    joblib.dump(tokenizer, tokenizer_path)
    print(f"\n💾 Tokenizer saved: {tokenizer_path}")
    
    # Save vectorization config
    vec_config = {
        'vocab_size': int(vocab_size),
        'max_sequence_length': CONFIG['vectorization']['max_sequence_length'],
        'embedding_dim': CONFIG['vectorization']['embedding_dim'],
        'total_words_in_corpus': int(len(tokenizer.word_index)),
        'mean_seq_length': float(np.mean(seq_lengths)),
        'median_seq_length': float(np.median(seq_lengths)),
        'max_seq_length': int(max(seq_lengths)),
        'percentile_95': float(np.percentile(seq_lengths, 95)),
    }
    with open(f"{CONFIG['output']['results_dir']}/vectorization_config.json", 'w') as f:
        json.dump(vec_config, f, indent=2)
    
    print("\n✅ Phase 3 complete — Vectorization done.")
    return X, labels, tokenizer, vocab_size


# ============================================================
# PHASE 4: Model Development
# ============================================================
def phase4_model_development(X, labels, vocab_size):
    banner("🧠 PHASE 4 — MODEL DEVELOPMENT")
    
    max_length = CONFIG['vectorization']['max_sequence_length']
    embedding_dim = CONFIG['vectorization']['embedding_dim']
    
    # Split data
    print("📊 Splitting dataset...")
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, labels,
        test_size=CONFIG['training']['test_size'],
        random_state=CONFIG['training']['random_state'],
        stratify=labels
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=CONFIG['training']['val_size'],
        random_state=CONFIG['training']['random_state'],
        stratify=y_train_full
    )
    
    print(f"   Train: {X_train.shape[0]:,} samples")
    print(f"   Val:   {X_val.shape[0]:,} samples")
    print(f"   Test:  {X_test.shape[0]:,} samples")
    
    all_metrics = []
    histories = {}
    
    # ---- Model 1: ANN (Baseline) ----
    banner("🔷 MODEL 1 — ANN (Baseline)", char="-")
    
    ann_model = build_ann_model(vocab_size, embedding_dim, max_length)
    ann_model.summary()
    
    print("\n🏋️ Training ANN...")
    ann_history = ann_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=CONFIG['training']['epochs'],
        batch_size=CONFIG['training']['batch_size'],
        callbacks=get_training_callbacks('ann', CONFIG['output']['models_dir']),
        verbose=1
    )
    
    ann_metrics = evaluate_model(ann_model, X_test, y_test, "ANN")
    all_metrics.append(ann_metrics)
    histories['ANN'] = ann_history
    
    plot_training_history(
        ann_history, 'ANN',
        f"{CONFIG['output']['results_dir']}/ann_training_history.png"
    )
    plot_confusion_matrix(
        np.array(ann_metrics['confusion_matrix']), 'ANN',
        f"{CONFIG['output']['results_dir']}/ann_confusion_matrix.png"
    )
    
    # ---- Model 2: SimpleRNN ----
    banner("🔶 MODEL 2 — SimpleRNN (Sequential)", char="-")
    
    rnn_model = build_simplernn_model(vocab_size, embedding_dim, max_length)
    rnn_model.summary()
    
    print("\n🏋️ Training SimpleRNN...")
    rnn_history = rnn_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=CONFIG['training']['epochs'],
        batch_size=CONFIG['training']['batch_size'],
        callbacks=get_training_callbacks('simplernn', CONFIG['output']['models_dir']),
        verbose=1
    )
    
    rnn_metrics = evaluate_model(rnn_model, X_test, y_test, "SimpleRNN")
    all_metrics.append(rnn_metrics)
    histories['SimpleRNN'] = rnn_history
    
    plot_training_history(
        rnn_history, 'SimpleRNN',
        f"{CONFIG['output']['results_dir']}/simplernn_training_history.png"
    )
    plot_confusion_matrix(
        np.array(rnn_metrics['confusion_matrix']), 'SimpleRNN',
        f"{CONFIG['output']['results_dir']}/simplernn_confusion_matrix.png"
    )
    
    # ---- Model 3: LSTM (Primary) ----
    banner("🟣 MODEL 3 — LSTM (Primary)", char="-")
    
    lstm_model = build_lstm_model(vocab_size, embedding_dim, max_length)
    lstm_model.summary()
    
    print("\n🏋️ Training LSTM...")
    lstm_history = lstm_model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=CONFIG['training']['epochs'],
        batch_size=CONFIG['training']['batch_size'],
        callbacks=get_training_callbacks('lstm', CONFIG['output']['models_dir']),
        verbose=1
    )
    
    lstm_metrics = evaluate_model(lstm_model, X_test, y_test, "LSTM")
    all_metrics.append(lstm_metrics)
    histories['LSTM'] = lstm_history
    
    plot_training_history(
        lstm_history, 'LSTM',
        f"{CONFIG['output']['results_dir']}/lstm_training_history.png"
    )
    plot_confusion_matrix(
        np.array(lstm_metrics['confusion_matrix']), 'LSTM',
        f"{CONFIG['output']['results_dir']}/lstm_confusion_matrix.png"
    )
    
    # Print model comparison
    print_model_comparison_table({
        'ANN': ann_model,
        'SimpleRNN': rnn_model,
        'LSTM': lstm_model
    })
    
    # Save training histories
    for name, hist in histories.items():
        hist_data = {
            'accuracy': [float(v) for v in hist.history['accuracy']],
            'val_accuracy': [float(v) for v in hist.history['val_accuracy']],
            'loss': [float(v) for v in hist.history['loss']],
            'val_loss': [float(v) for v in hist.history['val_loss']],
        }
        with open(f"{CONFIG['output']['results_dir']}/{name.lower()}_history.json", 'w') as f:
            json.dump(hist_data, f, indent=2)
    
    print("\n✅ Phase 4 complete — All models trained and evaluated.")
    return all_metrics, histories


# ============================================================
# PHASE 5: Model Comparison
# ============================================================
def phase5_comparison(all_metrics):
    banner("🏆 PHASE 5 — MODEL COMPARISON")
    
    # Create comparison table
    comparison_df = create_comparison_table(all_metrics)
    
    # Generate comparison charts
    plot_comparison_chart(
        comparison_df,
        f"{CONFIG['output']['results_dir']}/model_comparison_chart.png"
    )
    
    # ROC curves
    plot_roc_curve(
        all_metrics,
        f"{CONFIG['output']['results_dir']}/roc_curves.png"
    )
    
    # Save results
    combined = save_results(
        all_metrics, comparison_df,
        CONFIG['output']['results_dir']
    )
    
    # Determine winner
    best = comparison_df.loc[comparison_df['Accuracy_raw'].idxmax()]
    
    print(f"\n🥇 BEST MODEL: {best['Model']}")
    print(f"   Accuracy:  {best['Accuracy']}")
    print(f"   F1 Score:  {best['F1 Score']}")
    print(f"   ROC AUC:   {best.get('ROC AUC', 'N/A')}")
    
    print("\n✅ Phase 5 complete — Comparison dashboard generated.")
    return comparison_df


# ============================================================
# MAIN EXECUTION
# ============================================================
def main():
    banner("🚀 AI-POWERED FAKE NEWS DETECTION PLATFORM", char="*", width=70)
    print(f"  TensorFlow version: {tf.__version__}")
    print(f"  GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
    
    # Check for dataset files
    if not os.path.exists(CONFIG['data']['fake_path']):
        print(f"\n❌ ERROR: {CONFIG['data']['fake_path']} not found!")
        print("   Please download the dataset from Kaggle:")
        print("   https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset")
        print("   Place Fake.csv and True.csv in the 'data/' directory.")
        sys.exit(1)
    
    if not os.path.exists(CONFIG['data']['true_path']):
        print(f"\n❌ ERROR: {CONFIG['data']['true_path']} not found!")
        sys.exit(1)
    
    # Execute pipeline phases
    df, analysis = phase1_dataset_analysis()
    df = phase2_preprocessing(df)
    X, labels, tokenizer, vocab_size = phase3_vectorization(df)
    all_metrics, histories = phase4_model_development(X, labels, vocab_size)
    comparison_df = phase5_comparison(all_metrics)
    
    # Final summary
    banner("✅ TRAINING PIPELINE COMPLETE", char="*", width=70)
    print("  📂 Saved Artifacts:")
    print(f"     Models:    {CONFIG['output']['models_dir']}/")
    print(f"     Results:   {CONFIG['output']['results_dir']}/")
    print(f"     Tokenizer: {CONFIG['output']['models_dir']}/tokenizer.pkl")
    print()
    print("  🚀 Next Steps:")
    print("     1. Run the Streamlit app:  streamlit run app.py")
    print("     2. Review results in the results/ directory")
    print("     3. Check model comparison at results/combined_results.json")
    print()


if __name__ == "__main__":
    main()
