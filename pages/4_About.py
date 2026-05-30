"""
📋 About Project — Detailed project information, architecture, and deployment guide.
"""

import streamlit as st

st.set_page_config(page_title="About | FakeGuard AI", page_icon="📋", layout="wide")

# ============================================================
# CSS
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    .stApp { font-family: 'Inter', sans-serif; }
    #MainMenu, footer, header { visibility: hidden; }
    
    .page-header {
        font-size: 2rem; font-weight: 800;
        background: linear-gradient(135deg, #6C63FF, #4ECDC4);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .page-subtitle { color: rgba(224,224,224,0.6); font-size: 1rem; margin-bottom: 2rem; }
    
    .about-card {
        background: linear-gradient(145deg, #1a1d2b, #14162b);
        border-radius: 16px;
        padding: 2rem;
        border: 1px solid rgba(108,99,255,0.12);
        margin-bottom: 1.5rem;
    }
    .about-card h3 {
        color: #FFFFFF;
        font-weight: 700;
        margin-bottom: 1rem;
        font-size: 1.2rem;
    }
    .about-card p, .about-card li {
        color: rgba(224,224,224,0.7);
        line-height: 1.8;
        font-size: 0.95rem;
    }
    .about-card ul { padding-left: 1.5rem; }
    .about-card code {
        background: rgba(108,99,255,0.15);
        color: #B0ACFF;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
        font-size: 0.85rem;
    }
    
    .phase-card {
        background: rgba(255,255,255,0.03);
        border-radius: 12px;
        padding: 1.2rem;
        border-left: 3px solid #6C63FF;
        margin-bottom: 1rem;
        transition: all 0.3s ease;
    }
    .phase-card:hover {
        background: rgba(108,99,255,0.05);
        transform: translateX(5px);
    }
    .phase-number {
        background: linear-gradient(135deg, #6C63FF, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 0.9rem;
    }
    .phase-title {
        color: #FFFFFF;
        font-weight: 700;
        font-size: 1rem;
    }
    .phase-desc {
        color: rgba(224,224,224,0.5);
        font-size: 0.85rem;
        margin-top: 0.3rem;
    }
    
    .tech-badge {
        display: inline-block;
        background: rgba(108,99,255,0.1);
        border: 1px solid rgba(108,99,255,0.2);
        color: #B0ACFF;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-size: 0.85rem;
        font-weight: 500;
        margin: 0.3rem;
        transition: all 0.2s ease;
    }
    .tech-badge:hover {
        background: rgba(108,99,255,0.2);
        transform: translateY(-2px);
    }
    
    .deliverable-item {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.75rem 1rem;
        background: rgba(255,255,255,0.02);
        border-radius: 8px;
        margin-bottom: 0.5rem;
        transition: all 0.3s ease;
    }
    .deliverable-item:hover {
        background: rgba(108,99,255,0.05);
    }
    .deliverable-check {
        color: #4ECDC4;
        font-size: 1.2rem;
    }
    .deliverable-text {
        color: rgba(224,224,224,0.8);
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Page Content
# ============================================================
st.markdown('<div class="page-header">📋 About This Project</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">A comprehensive deep learning platform for detecting fake news using LSTM neural networks.</div>', unsafe_allow_html=True)

# Project Overview
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    <div class="about-card">
        <h3>🎯 Project Goal</h3>
        <p>
            Build a production-quality <strong>Fake News Detection Platform</strong> using Deep Learning 
            and Natural Language Processing. The system classifies news articles as <strong>FAKE</strong> or 
            <strong>REAL</strong> using the Fake and Real News Dataset from Kaggle.
        </p>
        <p>
            The project focuses on <strong>prediction accuracy</strong>, <strong>model comparison</strong>, 
            <strong>clean architecture</strong>, and a <strong>modern user experience</strong>.
        </p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="about-card" style="text-align: center;">
        <h3>📊 Project Stats</h3>
        <div style="font-size: 2.5rem; margin: 0.5rem 0;">🛡️</div>
        <p style="font-weight: 700; color: #FFFFFF;">FakeGuard AI</p>
        <p>v1.0.0</p>
        <p style="font-size: 0.85rem;">
            <span class="tech-badge">Deep Learning</span>
            <span class="tech-badge">NLP</span>
            <span class="tech-badge">LSTM</span>
        </p>
    </div>
    """, unsafe_allow_html=True)

# Dataset Info
st.markdown("""
<div class="about-card">
    <h3>📦 Dataset Information</h3>
    <p>
        <strong>Source:</strong> <a href="https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset" 
        style="color: #6C63FF;">Fake and Real News Dataset (Kaggle)</a><br>
        <strong>Files:</strong> <code>Fake.csv</code> (23,481 articles) and <code>True.csv</code> (21,417 articles)<br>
        <strong>Total:</strong> ~44,898 articles<br>
        <strong>Columns:</strong> title, text, subject, date<br>
        <strong>Labels:</strong> Fake = 0, Real = 1
    </p>
</div>
""", unsafe_allow_html=True)

# Development Phases
st.markdown("### 🗺️ Development Roadmap")

phases = [
    ("Phase 1", "Dataset Analysis", "Shape, missing values, duplicates, class distribution, subject analysis, article lengths"),
    ("Phase 2", "NLP Preprocessing", "Lowercase, URL/HTML removal, punctuation, stopwords, lemmatization, tokenization"),
    ("Phase 3", "Text Vectorization", "Tokenizer, vocabulary, sequences, padding, max length analysis"),
    ("Phase 4", "Model Development", "ANN (baseline), SimpleRNN (sequential), LSTM (primary) — train and evaluate all three"),
    ("Phase 5", "Model Comparison", "Performance metrics, comparison charts, ROC curves, confusion matrices"),
    ("Phase 6", "Streamlit Application", "Dashboard, detection page, analytics, model comparison, deployment"),
]

for num, title, desc in phases:
    st.markdown(f"""
    <div class="phase-card">
        <div class="phase-number">{num}</div>
        <div class="phase-title">{title}</div>
        <div class="phase-desc">{desc}</div>
    </div>
    """, unsafe_allow_html=True)

# Technology Stack
st.markdown("### 🛠️ Technology Stack")

tech_col1, tech_col2, tech_col3 = st.columns(3)

with tech_col1:
    st.markdown("""
    <div class="about-card">
        <h3>🧠 Deep Learning</h3>
        <span class="tech-badge">TensorFlow 2.x</span>
        <span class="tech-badge">Keras</span>
        <span class="tech-badge">LSTM</span>
        <span class="tech-badge">SimpleRNN</span>
        <span class="tech-badge">ANN / Dense</span>
        <span class="tech-badge">Embedding</span>
    </div>
    """, unsafe_allow_html=True)

with tech_col2:
    st.markdown("""
    <div class="about-card">
        <h3>📝 NLP & Data</h3>
        <span class="tech-badge">NLTK</span>
        <span class="tech-badge">Pandas</span>
        <span class="tech-badge">NumPy</span>
        <span class="tech-badge">Scikit-learn</span>
        <span class="tech-badge">BeautifulSoup</span>
        <span class="tech-badge">WordCloud</span>
    </div>
    """, unsafe_allow_html=True)

with tech_col3:
    st.markdown("""
    <div class="about-card">
        <h3>📊 Visualization & UI</h3>
        <span class="tech-badge">Streamlit</span>
        <span class="tech-badge">Plotly</span>
        <span class="tech-badge">Matplotlib</span>
        <span class="tech-badge">Seaborn</span>
        <span class="tech-badge">Custom CSS</span>
        <span class="tech-badge">HTML5</span>
    </div>
    """, unsafe_allow_html=True)

# Architecture
st.markdown("### 🏗️ LSTM Model Architecture")

st.markdown("""
<div class="about-card">
    <div style="text-align: center; padding: 1rem;">
        <div style="display: flex; flex-direction: column; align-items: center; gap: 0.5rem;">
            <div style="background: rgba(108,99,255,0.15); padding: 0.8rem 2rem; border-radius: 8px; 
                        border: 1px solid rgba(108,99,255,0.3); color: #B0ACFF; font-weight: 600;">
                📝 Input Text (News Article)
            </div>
            <div style="color: rgba(224,224,224,0.3); font-size: 1.5rem;">↓</div>
            <div style="background: rgba(78,205,196,0.15); padding: 0.8rem 2rem; border-radius: 8px; 
                        border: 1px solid rgba(78,205,196,0.3); color: #4ECDC4; font-weight: 600;">
                🔤 Embedding Layer (128-dim)
            </div>
            <div style="color: rgba(224,224,224,0.3); font-size: 1.5rem;">↓</div>
            <div style="background: rgba(108,99,255,0.15); padding: 0.8rem 2rem; border-radius: 8px; 
                        border: 1px solid rgba(108,99,255,0.3); color: #B0ACFF; font-weight: 600;">
                💧 Spatial Dropout (0.3)
            </div>
            <div style="color: rgba(224,224,224,0.3); font-size: 1.5rem;">↓</div>
            <div style="background: rgba(255,217,61,0.15); padding: 0.8rem 2rem; border-radius: 8px; 
                        border: 1px solid rgba(255,217,61,0.3); color: #FFD93D; font-weight: 700; font-size: 1.1rem;">
                🧠 LSTM (128 units)
            </div>
            <div style="color: rgba(224,224,224,0.3); font-size: 1.5rem;">↓</div>
            <div style="background: rgba(78,205,196,0.15); padding: 0.8rem 2rem; border-radius: 8px; 
                        border: 1px solid rgba(78,205,196,0.3); color: #4ECDC4; font-weight: 600;">
                🔗 Dense (128) + BatchNorm + Dropout
            </div>
            <div style="color: rgba(224,224,224,0.3); font-size: 1.5rem;">↓</div>
            <div style="background: rgba(108,99,255,0.15); padding: 0.8rem 2rem; border-radius: 8px; 
                        border: 1px solid rgba(108,99,255,0.3); color: #B0ACFF; font-weight: 600;">
                🔗 Dense (64) + Dropout
            </div>
            <div style="color: rgba(224,224,224,0.3); font-size: 1.5rem;">↓</div>
            <div style="background: rgba(255,107,107,0.15); padding: 0.8rem 2rem; border-radius: 8px; 
                        border: 1px solid rgba(255,107,107,0.3); color: #FF6B6B; font-weight: 700;">
                📊 Output (Sigmoid) → FAKE / REAL
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Deliverables
st.markdown("### ✅ Project Deliverables")

deliverables = [
    ("✅", "Jupyter Notebook / Training Script (Research & Training)"),
    ("✅", "NLP Preprocessing Pipeline (Reusable Functions)"),
    ("✅", "ANN Model (Baseline)"),
    ("✅", "SimpleRNN Model (Sequential Learning)"),
    ("✅", "LSTM Model (Primary — Best Accuracy)"),
    ("✅", "Streamlit Application (Production Dashboard)"),
    ("✅", "Model Comparison Dashboard (Side-by-side Analysis)"),
    ("✅", "Why LSTM Wins Section (Mandatory Explanation)"),
    ("✅", "Saved Models & Tokenizer (Deployment Ready)"),
    ("✅", "README & Documentation"),
]

del_html = ""
for check, text in deliverables:
    del_html += f"""
    <div class="deliverable-item">
        <span class="deliverable-check">{check}</span>
        <span class="deliverable-text">{text}</span>
    </div>
    """

st.markdown(f'<div class="about-card">{del_html}</div>', unsafe_allow_html=True)

# Deployment Guide
st.markdown("### 🚀 Deployment Guide")

deploy_col1, deploy_col2 = st.columns(2)

with deploy_col1:
    st.markdown("""
    <div class="about-card">
        <h3>💻 Local Setup</h3>
        <ol style="color: rgba(224,224,224,0.7); line-height: 2;">
            <li>Clone the repository</li>
            <li><code>pip install -r requirements.txt</code></li>
            <li>Download dataset from Kaggle → <code>data/</code></li>
            <li><code>python train_pipeline.py</code></li>
            <li><code>streamlit run app.py</code></li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

with deploy_col2:
    st.markdown("""
    <div class="about-card">
        <h3>☁️ Streamlit Cloud</h3>
        <ol style="color: rgba(224,224,224,0.7); line-height: 2;">
            <li>Push to GitHub</li>
            <li>Go to <a href="https://share.streamlit.io" style="color: #6C63FF;">share.streamlit.io</a></li>
            <li>Select your repo</li>
            <li>Set main file: <code>app.py</code></li>
            <li>Deploy!</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 1.5rem; color: rgba(224,224,224,0.4);">
    <div style="font-size: 1.2rem; margin-bottom: 0.5rem;">🛡️ FakeGuard AI</div>
    <div style="font-size: 0.85rem;">
        AI-Powered Fake News Detection Platform<br>
        Built with Deep Learning, NLP, LSTM & Streamlit
    </div>
</div>
""", unsafe_allow_html=True)
