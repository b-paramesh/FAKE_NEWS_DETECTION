"""
==============================================
Model Evaluation & Visualization
==============================================
Comprehensive evaluation metrics, confusion matrices,
ROC curves, and model comparison utilities.
==============================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve
)
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
import os


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Comprehensive model evaluation with all metrics.
    
    Parameters:
        model: Trained Keras model
        X_test: Test features
        y_test: True labels
        model_name: Name for display
    
    Returns:
        dict: Evaluation metrics
    """
    # Predictions
    y_pred_proba = model.predict(X_test, verbose=0).flatten()
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    # Calculate metrics
    metrics = {
        'model_name': model_name,
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'f1_score': float(f1_score(y_test, y_pred, zero_division=0)),
        'predictions': y_pred.tolist(),
        'probabilities': y_pred_proba.tolist(),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'classification_report': classification_report(y_test, y_pred, output_dict=True)
    }
    
    # ROC curve data
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    metrics['roc_auc'] = float(auc(fpr, tpr))
    metrics['fpr'] = fpr.tolist()
    metrics['tpr'] = tpr.tolist()
    
    # Print results
    print(f"\n{'='*50}")
    print(f"📊 {model_name} — Evaluation Results")
    print(f"{'='*50}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1_score']:.4f}")
    print(f"  ROC AUC:   {metrics['roc_auc']:.4f}")
    print(f"{'='*50}")
    
    return metrics


def plot_confusion_matrix(cm, model_name, save_path=None):
    """Generate and save a confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Fake', 'Real'],
        yticklabels=['Fake', 'Real'],
        ax=ax, cbar_kws={'label': 'Count'},
        annot_kws={'size': 16, 'weight': 'bold'}
    )
    
    ax.set_xlabel('Predicted Label', fontsize=13, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=13, fontweight='bold')
    ax.set_title(f'{model_name} — Confusion Matrix', fontsize=15, fontweight='bold', pad=15)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"  💾 Confusion matrix saved: {save_path}")
    
    plt.close(fig)
    return fig


def plot_roc_curve(metrics_list, save_path=None):
    """Generate ROC curves for multiple models."""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = ['#FF6B6B', '#4ECDC4', '#6C63FF', '#FFD93D']
    
    for i, metrics in enumerate(metrics_list):
        color = colors[i % len(colors)]
        ax.plot(
            metrics['fpr'], metrics['tpr'],
            color=color, lw=2.5,
            label=f"{metrics['model_name']} (AUC = {metrics['roc_auc']:.4f})"
        )
    
    # Diagonal reference line
    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.5, label='Random Classifier')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=13, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=13, fontweight='bold')
    ax.set_title('ROC Curve Comparison', fontsize=15, fontweight='bold', pad=15)
    ax.legend(loc='lower right', fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"  💾 ROC curve saved: {save_path}")
    
    plt.close(fig)
    return fig


def plot_training_history(history, model_name, save_path=None):
    """Plot training and validation accuracy/loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Accuracy plot
    axes[0].plot(history.history['accuracy'], label='Train Accuracy',
                 color='#6C63FF', lw=2)
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy',
                 color='#FF6B6B', lw=2)
    axes[0].set_title(f'{model_name} — Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Loss plot
    axes[1].plot(history.history['loss'], label='Train Loss',
                 color='#6C63FF', lw=2)
    axes[1].plot(history.history['val_loss'], label='Val Loss',
                 color='#FF6B6B', lw=2)
    axes[1].set_title(f'{model_name} — Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"  💾 Training history saved: {save_path}")
    
    plt.close(fig)
    return fig


def create_comparison_table(all_metrics):
    """
    Create a comparison DataFrame from multiple model metrics.
    
    Parameters:
        all_metrics (list): List of metrics dicts from evaluate_model()
    
    Returns:
        pd.DataFrame: Comparison table
    """
    rows = []
    for m in all_metrics:
        rows.append({
            'Model': m['model_name'],
            'Accuracy': f"{m['accuracy']*100:.2f}%",
            'Precision': f"{m['precision']*100:.2f}%",
            'Recall': f"{m['recall']*100:.2f}%",
            'F1 Score': f"{m['f1_score']*100:.2f}%",
            'ROC AUC': f"{m['roc_auc']*100:.2f}%",
            'Accuracy_raw': m['accuracy'],
            'Precision_raw': m['precision'],
            'Recall_raw': m['recall'],
            'F1_raw': m['f1_score'],
            'AUC_raw': m['roc_auc']
        })
    
    df = pd.DataFrame(rows)
    
    # Highlight the best model
    best_idx = df['Accuracy_raw'].idxmax()
    best_model = df.loc[best_idx, 'Model']
    
    print("\n" + "=" * 80)
    print("🏆 MODEL COMPARISON RESULTS")
    print("=" * 80)
    display_cols = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC']
    print(df[display_cols].to_string(index=False))
    print(f"\n🥇 Best Model: {best_model}")
    print("=" * 80)
    
    return df


def plot_comparison_chart(comparison_df, save_path=None):
    """Generate grouped bar chart comparing all models."""
    models = comparison_df['Model'].tolist()
    metrics = ['Accuracy_raw', 'Precision_raw', 'Recall_raw', 'F1_raw', 'AUC_raw']
    labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC AUC']
    colors = ['#6C63FF', '#4ECDC4', '#FF6B6B', '#FFD93D', '#95E1D3']
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    x = np.arange(len(models))
    width = 0.15
    
    for i, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
        values = comparison_df[metric].tolist()
        bars = ax.bar(x + i * width, values, width, label=label, color=color,
                      edgecolor='white', linewidth=0.5)
        
        # Add value labels on top
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax.set_xlabel('Model', fontsize=13, fontweight='bold')
    ax.set_ylabel('Score', fontsize=13, fontweight='bold')
    ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold', pad=15)
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(models, fontsize=12)
    ax.legend(fontsize=10, loc='lower right')
    ax.set_ylim(0, 1.12)
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print(f"  💾 Comparison chart saved: {save_path}")
    
    plt.close(fig)
    return fig


def save_results(all_metrics, comparison_df, save_dir='results'):
    """Save all evaluation results to JSON and CSV files."""
    os.makedirs(save_dir, exist_ok=True)
    
    # Save individual model metrics
    for m in all_metrics:
        # Create a serializable copy
        serializable = {k: v for k, v in m.items()
                       if k not in ['predictions', 'probabilities', 'fpr', 'tpr']}
        
        filename = os.path.join(save_dir, f"{m['model_name'].lower().replace(' ', '_')}_metrics.json")
        with open(filename, 'w') as f:
            json.dump(serializable, f, indent=2)
    
    # Save comparison table
    comparison_df.to_csv(os.path.join(save_dir, 'model_comparison.csv'), index=False)
    
    # Save combined results for Streamlit
    combined = {
        'models': {},
        'best_model': comparison_df.loc[comparison_df['Accuracy_raw'].idxmax(), 'Model']
    }
    
    for m in all_metrics:
        combined['models'][m['model_name']] = {
            'accuracy': m['accuracy'],
            'precision': m['precision'],
            'recall': m['recall'],
            'f1_score': m['f1_score'],
            'roc_auc': m['roc_auc'],
            'confusion_matrix': m['confusion_matrix']
        }
    
    with open(os.path.join(save_dir, 'combined_results.json'), 'w') as f:
        json.dump(combined, f, indent=2)
    
    print(f"\n✅ All results saved to '{save_dir}/' directory")
    
    return combined


def create_plotly_comparison(comparison_df):
    """Create interactive Plotly comparison chart for Streamlit."""
    models = comparison_df['Model'].tolist()
    
    fig = go.Figure()
    
    metrics = [
        ('Accuracy_raw', 'Accuracy', '#6C63FF'),
        ('Precision_raw', 'Precision', '#4ECDC4'),
        ('Recall_raw', 'Recall', '#FF6B6B'),
        ('F1_raw', 'F1 Score', '#FFD93D'),
        ('AUC_raw', 'ROC AUC', '#95E1D3')
    ]
    
    for col, name, color in metrics:
        fig.add_trace(go.Bar(
            name=name,
            x=models,
            y=comparison_df[col],
            marker_color=color,
            text=[f'{v:.3f}' for v in comparison_df[col]],
            textposition='outside',
            textfont=dict(size=11, color='white')
        ))
    
    fig.update_layout(
        title=dict(
            text='📊 Model Performance Comparison',
            font=dict(size=20, color='white'),
            x=0.5
        ),
        barmode='group',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        xaxis=dict(
            title='Model',
            gridcolor='rgba(255,255,255,0.1)'
        ),
        yaxis=dict(
            title='Score',
            range=[0, 1.15],
            gridcolor='rgba(255,255,255,0.1)'
        ),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='center',
            x=0.5
        ),
        height=500,
        margin=dict(t=100)
    )
    
    return fig


def create_plotly_confusion_matrix(cm, model_name):
    """Create interactive Plotly confusion matrix."""
    labels = ['Fake News', 'Real News']
    
    # Create annotations text
    text = [[f'{val}' for val in row] for row in cm]
    
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale='Blues',
        text=text,
        texttemplate='%{text}',
        textfont=dict(size=20, color='white'),
        hovertemplate='True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>'
    ))
    
    fig.update_layout(
        title=dict(
            text=f'{model_name} — Confusion Matrix',
            font=dict(size=16, color='white'),
            x=0.5
        ),
        xaxis=dict(title='Predicted Label', color='white'),
        yaxis=dict(title='True Label', color='white', autorange='reversed'),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        height=400,
        width=500
    )
    
    return fig


def create_plotly_roc_curves(all_metrics):
    """Create interactive Plotly ROC curves."""
    fig = go.Figure()
    
    colors = ['#FF6B6B', '#4ECDC4', '#6C63FF']
    
    for i, metrics in enumerate(all_metrics):
        fig.add_trace(go.Scatter(
            x=metrics['fpr'],
            y=metrics['tpr'],
            mode='lines',
            name=f"{metrics['model_name']} (AUC={metrics['roc_auc']:.4f})",
            line=dict(color=colors[i % len(colors)], width=2.5)
        ))
    
    # Diagonal
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(color='gray', width=1, dash='dash')
    ))
    
    fig.update_layout(
        title=dict(
            text='📈 ROC Curve Comparison',
            font=dict(size=18, color='white'),
            x=0.5
        ),
        xaxis=dict(
            title='False Positive Rate',
            gridcolor='rgba(255,255,255,0.1)',
            color='white'
        ),
        yaxis=dict(
            title='True Positive Rate',
            gridcolor='rgba(255,255,255,0.1)',
            color='white'
        ),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        height=500,
        legend=dict(
            yanchor='bottom',
            y=0.02,
            xanchor='right',
            x=0.98,
            bgcolor='rgba(0,0,0,0.5)'
        )
    )
    
    return fig
