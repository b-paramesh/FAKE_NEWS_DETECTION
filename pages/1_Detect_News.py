"""
📰 Detect News — Real-time Fake News Classification
Paste a news article and get instant FAKE/REAL prediction with confidence scores.
"""

import streamlit as st
import numpy as np
import os
import json
import sys

st.set_page_config(page_title="Detect News | FakeGuard AI", page_icon="📰", layout="wide")

# ============================================================
# CSS Styles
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
    
    /* Result Cards */
    .result-card {
        border-radius: 20px;
        padding: 2.5rem;
        text-align: center;
        position: relative;
        overflow: hidden;
        border: 2px solid;
    }
    .result-fake {
        background: linear-gradient(145deg, rgba(255,107,107,0.08), rgba(255,107,107,0.02));
        border-color: rgba(255,107,107,0.4);
    }
    .result-real {
        background: linear-gradient(145deg, rgba(78,205,196,0.08), rgba(78,205,196,0.02));
        border-color: rgba(78,205,196,0.4);
    }
    .result-icon { font-size: 4rem; margin-bottom: 0.5rem; }
    .result-label {
        font-size: 2rem;
        font-weight: 800;
        margin: 0.5rem 0;
    }
    .result-fake .result-label { color: #FF6B6B; }
    .result-real .result-label { color: #4ECDC4; }
    .result-confidence {
        font-size: 1.1rem;
        color: rgba(224,224,224,0.7);
        margin-top: 0.5rem;
    }
    .confidence-value {
        font-size: 2.8rem;
        font-weight: 900;
        margin: 0.5rem 0;
    }
    .result-fake .confidence-value { color: #FF6B6B; }
    .result-real .confidence-value { color: #4ECDC4; }
    
    /* Probability Bar */
    .prob-bar-container {
        background: rgba(255,255,255,0.05);
        border-radius: 12px;
        padding: 1.5rem;
        margin-top: 1.5rem;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .prob-bar-track {
        height: 12px;
        background: rgba(255,107,107,0.3);
        border-radius: 6px;
        overflow: hidden;
        margin: 1rem 0;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 6px;
        transition: width 1s ease;
    }
    .prob-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.85rem;
        color: rgba(224,224,224,0.6);
        font-weight: 600;
    }
    
    /* Tips Card */
    .tips-card {
        background: linear-gradient(145deg, #1a1d2b, #14162b);
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid rgba(255,255,255,0.06);
        margin-top: 1rem;
    }
    .tips-card h4 {
        color: #FFD93D;
        margin-bottom: 0.8rem;
    }
    .tips-card li {
        color: rgba(224,224,224,0.6);
        margin-bottom: 0.4rem;
        font-size: 0.9rem;
    }
    
    /* Text area styling */
    .stTextArea textarea {
        background: #14162b !important;
        border: 1px solid rgba(108,99,255,0.2) !important;
        border-radius: 12px !important;
        color: #E0E0E0 !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.95rem !important;
        padding: 1rem !important;
        transition: border-color 0.3s ease !important;
    }
    .stTextArea textarea:focus {
        border-color: rgba(108,99,255,0.5) !important;
        box-shadow: 0 0 20px rgba(108,99,255,0.1) !important;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #6C63FF, #5B54E0) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 2.5rem !important;
        font-weight: 700 !important;
        font-size: 1.05rem !important;
        letter-spacing: 0.5px !important;
        transition: all 0.3s ease !important;
        width: 100% !important;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #5B54E0, #4A44CC) !important;
        box-shadow: 0 8px 30px rgba(108,99,255,0.3) !important;
        transform: translateY(-2px) !important;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Load Model & Tokenizer
# ============================================================
@st.cache_resource
def load_model_and_tokenizer():
    """Load the trained LSTM model and tokenizer."""
    model = None
    tokenizer = None
    
    try:
        import tensorflow as tf
        model_path = 'models/lstm_best.keras'
        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
        else:
            # Try .h5 format
            model_path = 'models/lstm_best.h5'
            if os.path.exists(model_path):
                model = tf.keras.models.load_model(model_path)
    except Exception as e:
        st.error(f"Error loading model: {e}")
    
    try:
        import joblib
        tokenizer_path = 'models/tokenizer.pkl'
        if os.path.exists(tokenizer_path):
            tokenizer = joblib.load(tokenizer_path)
    except Exception as e:
        st.error(f"Error loading tokenizer: {e}")
    
    return model, tokenizer


@st.cache_data
def load_vectorization_config():
    """Load vectorization config for max sequence length."""
    config_path = 'results/vectorization_config.json'
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return json.load(f)
    return {'max_sequence_length': 300}


def preprocess_text(text):
    """Quick preprocessing for prediction."""
    import re
    import string
    
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    
    try:
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        stop_words = set(stopwords.words('english'))
        lemmatizer = WordNetLemmatizer()
        words = text.split()
        words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words and len(w) > 1]
        text = ' '.join(words)
    except Exception:
        pass
    
    return text


# ============================================================
# Page Content
# ============================================================
st.markdown('<div class="page-header">📰 News Article Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="page-subtitle">Paste a news article below to classify it as FAKE or REAL using our trained LSTM model.</div>', unsafe_allow_html=True)

# Load resources
model, tokenizer = load_model_and_tokenizer()
vec_config = load_vectorization_config()

col_input, col_result = st.columns([3, 2])

with col_input:
    # Text input
    article_text = st.text_area(
        "📝 Paste News Article Here",
        height=350,
        placeholder="Enter a news article to analyze...\n\nExample: The president announced a new policy today that will...",
        key="news_input"
    )
    
    # Character count
    if article_text:
        word_count = len(article_text.split())
        st.caption(f"📊 {len(article_text):,} characters · {word_count:,} words")
    
    # Analyze button
    analyze_clicked = st.button("🔍 Analyze News", use_container_width=True, type="primary")
    
    # Tips
    st.markdown("""
    <div class="tips-card">
        <h4>💡 Tips for Best Results</h4>
        <ul>
            <li>Paste the full article text for highest accuracy</li>
            <li>Include both headline and body text</li>
            <li>Longer articles give more reliable predictions</li>
            <li>Results are powered by our LSTM neural network</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with col_result:
    if analyze_clicked and article_text:
        if model is not None and tokenizer is not None:
            with st.spinner("🧠 Analyzing article..."):
                # Preprocess
                cleaned = preprocess_text(article_text)
                
                # Vectorize
                from tensorflow.keras.preprocessing.sequence import pad_sequences
                sequence = tokenizer.texts_to_sequences([cleaned])
                padded = pad_sequences(
                    sequence,
                    maxlen=vec_config.get('max_sequence_length', 300),
                    padding='post',
                    truncating='post'
                )
                
                # Predict
                prediction = model.predict(padded, verbose=0)[0][0]
                is_real = prediction >= 0.5
                confidence = prediction if is_real else (1 - prediction)
                
                # Display result
                if is_real:
                    st.markdown(f"""
                    <div class="result-card result-real">
                        <div class="result-icon">✅</div>
                        <div class="result-label">REAL NEWS</div>
                        <div class="result-confidence">Confidence Score</div>
                        <div class="confidence-value">{confidence*100:.2f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-card result-fake">
                        <div class="result-icon">🚨</div>
                        <div class="result-label">FAKE NEWS</div>
                        <div class="result-confidence">Confidence Score</div>
                        <div class="confidence-value">{confidence*100:.2f}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Probability bar
                real_prob = prediction * 100
                fake_prob = (1 - prediction) * 100
                
                st.markdown(f"""
                <div class="prob-bar-container">
                    <div style="font-weight:700; color:#fff; margin-bottom:0.5rem;">
                        📊 Prediction Probability
                    </div>
                    <div class="prob-bar-track">
                        <div class="prob-bar-fill" style="
                            width: {real_prob:.1f}%;
                            background: linear-gradient(90deg, #FF6B6B, #4ECDC4);
                        "></div>
                    </div>
                    <div class="prob-labels">
                        <span style="color:#FF6B6B;">🔴 Fake: {fake_prob:.2f}%</span>
                        <span style="color:#4ECDC4;">🟢 Real: {real_prob:.2f}%</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Additional info
                st.markdown("<br>", unsafe_allow_html=True)
                with st.expander("🔬 Analysis Details"):
                    st.markdown(f"**Model Used:** LSTM (Primary)")
                    st.markdown(f"**Raw Score:** {prediction:.6f}")
                    st.markdown(f"**Threshold:** 0.5")
                    st.markdown(f"**Words Analyzed:** {len(cleaned.split()):,}")
                    st.markdown(f"**Cleaned Text Length:** {len(cleaned):,} chars")
        else:
            st.markdown("""
            <div class="result-card" style="background: linear-gradient(145deg, rgba(255,217,61,0.08), rgba(255,217,61,0.02)); border-color: rgba(255,217,61,0.4);">
                <div class="result-icon">⚠️</div>
                <div class="result-label" style="color: #FFD93D;">Model Not Loaded</div>
                <div class="result-confidence" style="margin-top: 1rem;">
                    Please train the models first by running:<br>
                    <code style="color: #6C63FF;">python train_pipeline.py</code>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    elif analyze_clicked and not article_text:
        st.warning("⚠️ Please paste a news article to analyze.")
    
    else:
        # Default state
        st.markdown("""
        <div class="result-card" style="background: linear-gradient(145deg, #1a1d2b, #14162b); border-color: rgba(108,99,255,0.2);">
            <div class="result-icon">🔍</div>
            <div class="result-label" style="color: rgba(224,224,224,0.4);">Awaiting Input</div>
            <div class="result-confidence" style="margin-top: 0.5rem;">
                Paste a news article and click<br><strong>Analyze News</strong> to begin
            </div>
        </div>
        """, unsafe_allow_html=True)


# Sample articles section
st.markdown("---")
st.markdown("### 📌 Try Sample Articles")

def set_news_input(text):
    st.session_state.news_input = text

sample_col1, sample_col2 = st.columns(2)

with sample_col1:
    st.markdown("**🟢 Sample Real News**")
    sample_real = """WASHINGTON (Reuters) - The U.S. economy added 228,000 jobs in November, beating economists' expectations, while the unemployment rate held steady at 4.1 percent, the Labor Department said on Friday. The report showed continued strength in the labor market, with job gains across multiple sectors including healthcare, professional services, and manufacturing. Average hourly earnings rose 0.2 percent in November after increasing 0.1 percent in October."""
    st.button("Load Real Sample", key="load_real", on_click=set_news_input, args=(sample_real,))

with sample_col2:
    st.markdown("**🔴 Sample Fake News**")
    sample_fake = """BREAKING: Scientists have confirmed that the moon is actually made of cheese. NASA has been hiding this fact for decades, but a whistleblower inside the agency has finally come forward with classified documents proving the cover-up. The documents show that every moon mission was actually a cheese collection operation, and the samples brought back were processed and sold to major dairy companies."""
    st.button("Load Fake Sample", key="load_fake", on_click=set_news_input, args=(sample_fake,))
