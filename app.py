"""
==========================================================================
🚀 AI-Powered Fake News Detection Platform — Streamlit Application
==========================================================================
Main entry point for the Streamlit multi-page application.
This file renders the Home page with an overview dashboard.

Run: streamlit run app.py
==========================================================================
"""

import streamlit as st
import json
import os

# ============================================================
# Page Configuration
# ============================================================
st.set_page_config(
    page_title="AI Fake News Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': "AI-Powered Fake News Detection Platform — Built with Deep Learning & NLP"
    }
)

# ============================================================
# Custom CSS — Dark Professional Theme
# ============================================================
st.markdown("""
<style>
    /* ===== Import Google Fonts ===== */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap');

    /* ===== Global Styles ===== */
    .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* ===== Hide Streamlit Defaults ===== */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* ===== Hero Section ===== */
    .hero-container {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        border-radius: 20px;
        padding: 3rem 2.5rem;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
        border: 1px solid rgba(108, 99, 255, 0.2);
    }
    .hero-container::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(108,99,255,0.08) 0%, transparent 60%);
        animation: pulseGlow 6s ease-in-out infinite;
    }
    @keyframes pulseGlow {
        0%, 100% { transform: scale(1); opacity: 0.5; }
        50% { transform: scale(1.1); opacity: 1; }
    }
    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6C63FF, #4ECDC4, #FFD93D);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
        position: relative;
        z-index: 1;
        letter-spacing: -1px;
    }
    .hero-subtitle {
        font-size: 1.15rem;
        color: rgba(224, 224, 224, 0.8);
        font-weight: 400;
        position: relative;
        z-index: 1;
        line-height: 1.6;
        max-width: 700px;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(108, 99, 255, 0.15);
        border: 1px solid rgba(108, 99, 255, 0.3);
        color: #6C63FF;
        padding: 0.35rem 1rem;
        border-radius: 50px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 1px;
        text-transform: uppercase;
        margin-bottom: 1rem;
        position: relative;
        z-index: 1;
    }

    /* ===== Metric Cards ===== */
    .metric-card {
        background: linear-gradient(145deg, #1a1d2b 0%, #14162b 100%);
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid rgba(108, 99, 255, 0.15);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: rgba(108, 99, 255, 0.4);
        box-shadow: 0 12px 40px rgba(108, 99, 255, 0.15);
    }
    .metric-card::after {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        border-radius: 16px 16px 0 0;
    }
    .metric-card.purple::after { background: linear-gradient(90deg, #6C63FF, #8B83FF); }
    .metric-card.teal::after { background: linear-gradient(90deg, #4ECDC4, #6EDDD6); }
    .metric-card.coral::after { background: linear-gradient(90deg, #FF6B6B, #FF8E8E); }
    .metric-card.gold::after { background: linear-gradient(90deg, #FFD93D, #FFE566); }
    
    .metric-icon {
        font-size: 2.2rem;
        margin-bottom: 0.5rem;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0.25rem 0;
        letter-spacing: -0.5px;
    }
    .metric-label {
        font-size: 0.85rem;
        color: rgba(224, 224, 224, 0.6);
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* ===== Feature Cards ===== */
    .feature-card {
        background: linear-gradient(145deg, #1a1d2b 0%, #14162b 100%);
        border-radius: 16px;
        padding: 1.8rem;
        border: 1px solid rgba(255, 255, 255, 0.06);
        transition: all 0.3s ease;
        height: 100%;
    }
    .feature-card:hover {
        border-color: rgba(108, 99, 255, 0.3);
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.3);
    }
    .feature-icon {
        font-size: 2.5rem;
        margin-bottom: 1rem;
    }
    .feature-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 0.5rem;
    }
    .feature-desc {
        font-size: 0.9rem;
        color: rgba(224, 224, 224, 0.55);
        line-height: 1.6;
    }

    /* ===== Section Headers ===== */
    .section-header {
        font-size: 1.5rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 2.5rem 0 1.5rem 0;
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    .section-header::after {
        content: '';
        flex-grow: 1;
        height: 1px;
        background: linear-gradient(90deg, rgba(108, 99, 255, 0.4), transparent);
    }

    /* ===== Tech Stack Pills ===== */
    .tech-pill {
        display: inline-block;
        background: rgba(108, 99, 255, 0.1);
        border: 1px solid rgba(108, 99, 255, 0.2);
        color: #B0ACFF;
        padding: 0.4rem 1rem;
        border-radius: 50px;
        font-size: 0.82rem;
        font-weight: 500;
        margin: 0.25rem;
        transition: all 0.3s ease;
    }
    .tech-pill:hover {
        background: rgba(108, 99, 255, 0.2);
        border-color: rgba(108, 99, 255, 0.4);
        transform: translateY(-1px);
    }

    /* ===== Sidebar Styling ===== */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0E1117 0%, #141824 100%);
        border-right: 1px solid rgba(108, 99, 255, 0.1);
    }
    [data-testid="stSidebar"] .stMarkdown h1 {
        font-size: 1.3rem;
        background: linear-gradient(135deg, #6C63FF, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }

    /* ===== Scrollbar ===== */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0E1117; }
    ::-webkit-scrollbar-thumb {
        background: rgba(108, 99, 255, 0.3);
        border-radius: 10px;
    }
    ::-webkit-scrollbar-thumb:hover { background: rgba(108, 99, 255, 0.5); }

    /* ===== Status Indicators ===== */
    .status-online {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        background: rgba(78, 205, 196, 0.1);
        border: 1px solid rgba(78, 205, 196, 0.3);
        color: #4ECDC4;
        padding: 0.3rem 0.8rem;
        border-radius: 50px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .status-dot {
        width: 8px;
        height: 8px;
        background: #4ECDC4;
        border-radius: 50%;
        animation: blink 1.5s infinite;
    }
    @keyframes blink {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.3; }
    }

    /* ===== Responsive ===== */
    @media (max-width: 768px) {
        .hero-title { font-size: 1.8rem; }
        .hero-subtitle { font-size: 0.95rem; }
        .metric-value { font-size: 1.5rem; }
        .hero-container { padding: 2rem 1.5rem; }
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Load Results Data
# ============================================================
@st.cache_data
def load_results():
    """Load pre-computed results from training pipeline."""
    results = {}
    
    results_dir = 'results'
    
    # Combined results
    combined_path = os.path.join(results_dir, 'combined_results.json')
    if os.path.exists(combined_path):
        with open(combined_path, 'r') as f:
            results['combined'] = json.load(f)
    
    # Dataset analysis
    analysis_path = os.path.join(results_dir, 'dataset_analysis.json')
    if os.path.exists(analysis_path):
        with open(analysis_path, 'r') as f:
            results['analysis'] = json.load(f)
    
    # Vectorization config
    vec_path = os.path.join(results_dir, 'vectorization_config.json')
    if os.path.exists(vec_path):
        with open(vec_path, 'r') as f:
            results['vectorization'] = json.load(f)
    
    return results


# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.markdown("# 🛡️ FakeGuard AI")
    st.markdown("---")
    
    st.markdown("""
    <div class="status-online">
        <span class="status-dot"></span>
        System Online
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    st.markdown("""
    **Navigation**
    
    🏠 **Home** — Dashboard  
    📰 **Detect News** — Analyze articles  
    📊 **Analytics** — Data insights  
    🧠 **Model Comparison** — Performance  
    📋 **About** — Project details  
    """)
    
    st.markdown("---")
    
    # Check model status
    model_exists = os.path.exists('models/lstm_best.keras')
    tokenizer_exists = os.path.exists('models/tokenizer.pkl')
    
    st.markdown("**🔧 System Status**")
    st.markdown(f"- LSTM Model: {'✅ Loaded' if model_exists else '⏳ Not trained'}")
    st.markdown(f"- Tokenizer: {'✅ Ready' if tokenizer_exists else '⏳ Not ready'}")
    
    st.markdown("---")
    st.caption("Built with ❤️ using Deep Learning & NLP")
    st.caption("v1.0.0 | TensorFlow + Streamlit")


# ============================================================
# Home Page Content
# ============================================================

# Hero Section
st.markdown("""
<div class="hero-container">
    <div class="hero-badge">🤖 AI-Powered Detection Engine</div>
    <div class="hero-title">Fake News Detection Platform</div>
    <div class="hero-subtitle">
        Harness the power of Deep Learning and Natural Language Processing to detect 
        misinformation in real-time. Our LSTM-based neural network analyzes text patterns, 
        context, and linguistic cues to classify news articles with industry-leading accuracy.
    </div>
</div>
""", unsafe_allow_html=True)

# Load results
results = load_results()

# Metrics Row
st.markdown('<div class="section-header">📈 Platform Metrics</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

# Get metrics from results or use defaults
if results.get('combined'):
    best_model = results['combined'].get('best_model', 'LSTM')
    lstm_acc = results['combined']['models'].get('LSTM', {}).get('accuracy', 0)
    total_articles = results.get('analysis', {}).get('shape', [0])[0] if results.get('analysis') else 0
    model_count = len(results['combined'].get('models', {}))
else:
    best_model = 'LSTM'
    lstm_acc = 0
    total_articles = 0
    model_count = 3

with col1:
    st.markdown(f"""
    <div class="metric-card purple">
        <div class="metric-icon">📊</div>
        <div class="metric-label">Dataset Size</div>
        <div class="metric-value">{total_articles:,}</div>
        <div class="metric-label" style="font-size:0.75rem;">Total Articles</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    accuracy_display = f"{lstm_acc*100:.1f}%" if lstm_acc > 0 else "—"
    st.markdown(f"""
    <div class="metric-card teal">
        <div class="metric-icon">🎯</div>
        <div class="metric-label">Best Accuracy</div>
        <div class="metric-value">{accuracy_display}</div>
        <div class="metric-label" style="font-size:0.75rem;">LSTM Model</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card coral">
        <div class="metric-icon">🧠</div>
        <div class="metric-label">Models Trained</div>
        <div class="metric-value">{model_count}</div>
        <div class="metric-label" style="font-size:0.75rem;">ANN · RNN · LSTM</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card gold">
        <div class="metric-icon">🏆</div>
        <div class="metric-label">Best Model</div>
        <div class="metric-value">{best_model}</div>
        <div class="metric-label" style="font-size:0.75rem;">Primary Architecture</div>
    </div>
    """, unsafe_allow_html=True)

# Features Section
st.markdown('<div class="section-header">🚀 Platform Features</div>', unsafe_allow_html=True)

feat_col1, feat_col2, feat_col3 = st.columns(3)

with feat_col1:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🔍</div>
        <div class="feature-title">Real-Time Detection</div>
        <div class="feature-desc">
            Paste any news article and get instant FAKE/REAL classification 
            with confidence scores powered by our trained LSTM model.
        </div>
    </div>
    """, unsafe_allow_html=True)

with feat_col2:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">📊</div>
        <div class="feature-title">Interactive Analytics</div>
        <div class="feature-desc">
            Explore dataset insights with interactive Plotly charts — 
            class distributions, word clouds, subject analysis, and more.
        </div>
    </div>
    """, unsafe_allow_html=True)

with feat_col3:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">⚡</div>
        <div class="feature-title">Model Comparison</div>
        <div class="feature-desc">
            Compare ANN, SimpleRNN, and LSTM side-by-side with accuracy, 
            precision, recall, F1 scores, and ROC curves.
        </div>
    </div>
    """, unsafe_allow_html=True)

# Technology Stack
st.markdown('<div class="section-header">🛠️ Technology Stack</div>', unsafe_allow_html=True)

techs = [
    "TensorFlow", "Keras", "LSTM", "NLTK", "Pandas", "NumPy",
    "Scikit-learn", "Streamlit", "Plotly", "Seaborn", "Python 3.10+"
]

tech_html = ""
for tech in techs:
    tech_html += f'<span class="tech-pill">{tech}</span>'

st.markdown(f'<div style="margin-bottom: 2rem;">{tech_html}</div>', unsafe_allow_html=True)

# Quick Start Guide
st.markdown('<div class="section-header">⚡ Quick Start</div>', unsafe_allow_html=True)

col_qs1, col_qs2 = st.columns(2)

with col_qs1:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-title">🏋️ Train Models</div>
        <div class="feature-desc" style="color: #ccc;">
            <ol style="padding-left: 1.2rem; margin: 0.5rem 0;">
                <li>Download dataset from Kaggle</li>
                <li>Place <code>Fake.csv</code> & <code>True.csv</code> in <code>data/</code></li>
                <li>Run: <code>pip install -r requirements.txt</code></li>
                <li>Run: <code>python train_pipeline.py</code></li>
            </ol>
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_qs2:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-title">🚀 Use the App</div>
        <div class="feature-desc" style="color: #ccc;">
            <ol style="padding-left: 1.2rem; margin: 0.5rem 0;">
                <li>Navigate to <strong>📰 Detect News</strong></li>
                <li>Paste a news article</li>
                <li>Click <strong>Analyze News</strong></li>
                <li>View prediction & confidence score</li>
            </ol>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 1rem 0; color: rgba(224,224,224,0.4); font-size: 0.85rem;">
    🛡️ FakeGuard AI — Protecting Truth with Technology<br>
    <span style="font-size: 0.75rem;">Built with TensorFlow, LSTM, NLP & Streamlit</span>
</div>
""", unsafe_allow_html=True)
