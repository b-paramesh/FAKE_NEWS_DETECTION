"""
📊 Analytics — Interactive Dataset Visualization Dashboard
Explore dataset insights with interactive charts and word clouds.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
import os
import numpy as np

st.set_page_config(page_title="Analytics | FakeGuard AI", page_icon="📊", layout="wide")

# ============================================================
# CSS
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    .stApp { font-family: 'Inter', sans-serif; }
    #MainMenu, footer, header { visibility: hidden; }
    
    .page-header {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6C63FF, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .page-subtitle {
        color: rgba(224,224,224,0.6);
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .chart-container {
        background: linear-gradient(145deg, #1a1d2b, #14162b);
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid rgba(108,99,255,0.12);
        margin-bottom: 1.5rem;
    }
    .chart-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 1rem;
    }
    .stat-pill {
        display: inline-block;
        background: rgba(108,99,255,0.1);
        border: 1px solid rgba(108,99,255,0.2);
        color: #B0ACFF;
        padding: 0.4rem 1rem;
        border-radius: 50px;
        font-size: 0.82rem;
        font-weight: 500;
        margin: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Load Data
# ============================================================
@st.cache_data
def load_analytics_data():
    """Load all analytics data from results directory."""
    data = {}
    results_dir = 'results'
    
    files_to_load = {
        'analysis': 'dataset_analysis.json',
        'word_freq': 'word_frequencies.json',
        'word_freq_fake': 'word_freq_fake.json',
        'word_freq_real': 'word_freq_real.json',
        'vectorization': 'vectorization_config.json',
        'comparison': 'model_comparison.csv',
        'combined': 'combined_results.json',
        'lstm_history': 'lstm_history.json',
        'ann_history': 'ann_history.json',
        'simplernn_history': 'simplernn_history.json',
    }
    
    for key, filename in files_to_load.items():
        filepath = os.path.join(results_dir, filename)
        if os.path.exists(filepath):
            if filename.endswith('.json'):
                with open(filepath, 'r') as f:
                    data[key] = json.load(f)
            elif filename.endswith('.csv'):
                import pandas as pd
                data[key] = pd.read_csv(filepath)
    
    return data


# ============================================================
# Page Content
# ============================================================
st.markdown('<div class="page-header">📊 Analytics Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">Interactive dataset analysis and training insights powered by Plotly.</div>', unsafe_allow_html=True)

data = load_analytics_data()

if not data.get('analysis'):
    st.info("📝 No analytics data found. Please run `python train_pipeline.py` first to generate dataset analysis.")
    
    # Show demo charts
    st.markdown("### 📊 Demo Visualizations")
    st.markdown("Below are placeholder charts. Train the models to see real data.")
    
    # Demo class distribution
    fig = go.Figure(data=[go.Pie(
        labels=['Fake News', 'Real News'],
        values=[23481, 21417],
        hole=0.5,
        marker=dict(colors=['#FF6B6B', '#4ECDC4']),
        textfont=dict(size=14, color='white'),
        textinfo='label+percent'
    )])
    fig.update_layout(
        title=dict(text='Class Distribution (Demo)', font=dict(size=18, color='white'), x=0.5),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)
    st.stop()

# ============================================================
# Dataset Overview Stats
# ============================================================
analysis = data['analysis']

st.markdown("### 📋 Dataset Overview")

stats_col1, stats_col2, stats_col3, stats_col4 = st.columns(4)

def safe_format(val):
    try:
        return f"{int(val):,}"
    except (ValueError, TypeError):
        return str(val)

shape = analysis.get('shape', [0, 0])
total = shape[0] if isinstance(shape, list) else 0

with stats_col1:
    st.metric("Total Articles", safe_format(total))
with stats_col2:
    dupes = analysis.get('total_duplicates', 0)
    st.metric("Duplicates", safe_format(dupes))
with stats_col3:
    missing_vals = analysis.get('missing_values', {})
    if isinstance(missing_vals, dict):
        try:
            missing = sum(int(v) for v in missing_vals.values())
        except (ValueError, TypeError):
            missing = 0
    else:
        missing = 0
    st.metric("Missing Values", safe_format(missing))
with stats_col4:
    cols = analysis.get('columns', [])
    cols_len = len(cols) if isinstance(cols, list) else 0
    st.metric("Features", safe_format(cols_len))

# ============================================================
# Class Distribution
# ============================================================
st.markdown("---")
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown('<div class="chart-title">📊 Class Distribution</div>', unsafe_allow_html=True)
    
    class_dist = analysis.get('class_distribution', {})
    labels = []
    values = []
    for k, v in class_dist.items():
        label = "Real News" if str(k) == "1" else "Fake News"
        labels.append(label)
        values.append(v)
    
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.55,
        marker=dict(
            colors=['#FF6B6B', '#4ECDC4'],
            line=dict(color='#0E1117', width=3)
        ),
        textfont=dict(size=14, color='white'),
        textinfo='label+percent',
        hovertemplate='%{label}<br>Count: %{value:,}<br>Percentage: %{percent}<extra></extra>'
    )])
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        height=400,
        margin=dict(t=30, b=30),
        legend=dict(font=dict(size=13))
    )
    st.plotly_chart(fig, use_container_width=True)

with chart_col2:
    st.markdown('<div class="chart-title">📏 Article Length Distribution</div>', unsafe_allow_html=True)
    
    if 'word_count_stats' in analysis:
        stats = analysis['word_count_stats']
        
        # Create a histogram-like bar chart from stats
        categories = ['Min', 'Mean', 'Median', 'Max']
        def safe_float(val):
            try:
                return float(val) if val is not None else 0.0
            except (ValueError, TypeError):
                return 0.0
                
        vals = [safe_float(stats.get('min', 0)), safe_float(stats.get('mean', 0)), 
                safe_float(stats.get('median', 0)), safe_float(stats.get('max', 0))]
        
        fig = go.Figure(data=[go.Bar(
            x=categories,
            y=vals,
            marker=dict(
                color=['#FF6B6B', '#6C63FF', '#4ECDC4', '#FFD93D'],
                line=dict(width=0)
            ),
            text=[f'{v:,.0f}' for v in vals],
            textposition='outside',
            textfont=dict(color='white', size=13, family='Inter')
        )])
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            height=400,
            xaxis=dict(
                title='Statistic',
                gridcolor='rgba(255,255,255,0.05)',
                color='white'
            ),
            yaxis=dict(
                title='Word Count',
                gridcolor='rgba(255,255,255,0.08)',
                color='white'
            ),
            margin=dict(t=30, b=30)
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Article length data not available.")

# ============================================================
# Subject Distribution
# ============================================================
if 'subject_distribution' in analysis:
    st.markdown("---")
    st.markdown('<div class="chart-title">📰 Subject Distribution</div>', unsafe_allow_html=True)
    
    subject_dist = analysis['subject_distribution']
    subjects = list(subject_dist.keys())
    counts = list(subject_dist.values())
    
    colors_gradient = px.colors.sequential.Viridis[:len(subjects)]
    if len(colors_gradient) < len(subjects):
        colors_gradient = ['#6C63FF', '#4ECDC4', '#FF6B6B', '#FFD93D', 
                          '#95E1D3', '#B0ACFF', '#FF8E8E', '#FFE566'][:len(subjects)]
    
    fig = go.Figure(data=[go.Bar(
        x=subjects,
        y=counts,
        marker=dict(
            color=colors_gradient,
            line=dict(width=0)
        ),
        text=[f'{c:,}' for c in counts],
        textposition='outside',
        textfont=dict(color='white', size=12, family='Inter')
    )])
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        height=450,
        xaxis=dict(
            title='Subject',
            gridcolor='rgba(255,255,255,0.05)',
            color='white',
            tickangle=-30
        ),
        yaxis=dict(
            title='Article Count',
            gridcolor='rgba(255,255,255,0.08)',
            color='white'
        ),
        margin=dict(t=40, b=80)
    )
    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# Word Cloud / Top Keywords
# ============================================================
st.markdown("---")
wc_col1, wc_col2 = st.columns(2)

with wc_col1:
    st.markdown('<div class="chart-title">🔑 Top Keywords — Fake News</div>', unsafe_allow_html=True)
    
    if data.get('word_freq_fake'):
        words = list(data['word_freq_fake'].keys())[:20]
        freqs = list(data['word_freq_fake'].values())[:20]
        
        fig = go.Figure(data=[go.Bar(
            y=words[::-1],
            x=freqs[::-1],
            orientation='h',
            marker=dict(
                color='#FF6B6B',
                line=dict(width=0)
            ),
            text=[f'{f:,}' for f in freqs[::-1]],
            textposition='outside',
            textfont=dict(color='white', size=10)
        )])
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white', size=11),
            height=550,
            xaxis=dict(gridcolor='rgba(255,255,255,0.08)', color='white'),
            yaxis=dict(color='white'),
            margin=dict(l=100, r=60, t=20, b=40)
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Word frequency data not available for Fake News.")

with wc_col2:
    st.markdown('<div class="chart-title">🔑 Top Keywords — Real News</div>', unsafe_allow_html=True)
    
    if data.get('word_freq_real'):
        words = list(data['word_freq_real'].keys())[:20]
        freqs = list(data['word_freq_real'].values())[:20]
        
        fig = go.Figure(data=[go.Bar(
            y=words[::-1],
            x=freqs[::-1],
            orientation='h',
            marker=dict(
                color='#4ECDC4',
                line=dict(width=0)
            ),
            text=[f'{f:,}' for f in freqs[::-1]],
            textposition='outside',
            textfont=dict(color='white', size=10)
        )])
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white', size=11),
            height=550,
            xaxis=dict(gridcolor='rgba(255,255,255,0.08)', color='white'),
            yaxis=dict(color='white'),
            margin=dict(l=100, r=60, t=20, b=40)
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Word frequency data not available for Real News.")

# ============================================================
# Word Cloud
# ============================================================
if data.get('word_freq'):
    st.markdown("---")
    st.markdown('<div class="chart-title">☁️ Word Cloud — All Articles</div>', unsafe_allow_html=True)
    
    try:
        from wordcloud import WordCloud
        import matplotlib.pyplot as plt
        
        wc = WordCloud(
            width=1200, height=500,
            background_color='#0E1117',
            colormap='cool',
            max_words=150,
            max_font_size=120,
            min_font_size=10,
            contour_width=0,
            prefer_horizontal=0.7
        ).generate_from_frequencies(data['word_freq'])
        
        fig, ax = plt.subplots(figsize=(16, 7))
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        fig.patch.set_facecolor('#0E1117')
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    except ImportError:
        st.info("Install `wordcloud` package for word cloud visualization.")

# ============================================================
# Training Metrics
# ============================================================
st.markdown("---")
st.markdown('<div class="chart-title">📈 Training Performance</div>', unsafe_allow_html=True)

histories = {}
for name in ['ann', 'simplernn', 'lstm']:
    key = f'{name}_history'
    if data.get(key):
        histories[name.upper() if name != 'simplernn' else 'SimpleRNN'] = data[key]

if histories:
    train_col1, train_col2 = st.columns(2)
    
    colors = {'ANN': '#FF6B6B', 'SimpleRNN': '#FFD93D', 'LSTM': '#6C63FF'}
    
    with train_col1:
        fig = go.Figure()
        for name, hist in histories.items():
            fig.add_trace(go.Scatter(
                y=hist['accuracy'],
                mode='lines',
                name=f'{name} (Train)',
                line=dict(color=colors.get(name, '#ffffff'), width=2)
            ))
            fig.add_trace(go.Scatter(
                y=hist['val_accuracy'],
                mode='lines',
                name=f'{name} (Val)',
                line=dict(color=colors.get(name, '#ffffff'), width=2, dash='dash')
            ))
        
        fig.update_layout(
            title=dict(text='Accuracy Over Epochs', font=dict(color='white', size=16), x=0.5),
            xaxis=dict(title='Epoch', gridcolor='rgba(255,255,255,0.08)', color='white'),
            yaxis=dict(title='Accuracy', gridcolor='rgba(255,255,255,0.08)', color='white'),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            height=450,
            legend=dict(font=dict(size=10))
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with train_col2:
        fig = go.Figure()
        for name, hist in histories.items():
            fig.add_trace(go.Scatter(
                y=hist['loss'],
                mode='lines',
                name=f'{name} (Train)',
                line=dict(color=colors.get(name, '#ffffff'), width=2)
            ))
            fig.add_trace(go.Scatter(
                y=hist['val_loss'],
                mode='lines',
                name=f'{name} (Val)',
                line=dict(color=colors.get(name, '#ffffff'), width=2, dash='dash')
            ))
        
        fig.update_layout(
            title=dict(text='Loss Over Epochs', font=dict(color='white', size=16), x=0.5),
            xaxis=dict(title='Epoch', gridcolor='rgba(255,255,255,0.08)', color='white'),
            yaxis=dict(title='Loss', gridcolor='rgba(255,255,255,0.08)', color='white'),
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            height=450,
            legend=dict(font=dict(size=10))
        )
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Training history data not available. Run the training pipeline first.")

# Vectorization stats
if data.get('vectorization'):
    st.markdown("---")
    st.markdown('<div class="chart-title">📐 Vectorization Statistics</div>', unsafe_allow_html=True)
    
    vec = data['vectorization']
    v_col1, v_col2, v_col3, v_col4 = st.columns(4)
    
    with v_col1:
        st.metric("Vocabulary Size", safe_format(vec.get('vocab_size', 0)))
    with v_col2:
        st.metric("Max Seq Length", safe_format(vec.get('max_sequence_length', 0)))
    with v_col3:
        st.metric("Mean Seq Length", safe_format(vec.get('mean_seq_length', 0)))
    with v_col4:
        st.metric("95th Percentile", safe_format(vec.get('percentile_95', 0)))
