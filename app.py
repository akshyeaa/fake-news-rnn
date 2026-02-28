import streamlit as st
import re
import numpy as np
import tensorflow as tf
import json
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json
import google.generativeai as genai

# ===============================
# CONFIG
# ===============================
MODEL_PATH = "fake_news_rnn.keras"     # weights file
TOKENIZER_PATH = "tokenizer.json"      # JSON tokenizer
MAX_LEN = 150
VOCAB_SIZE = 10000   # Change if different during training

st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="wide"
)

# ===============================
# HEADER STYLE
# ===============================
st.markdown("""
<style>
.main-title {
    font-size: 42px;
    font-weight: bold;
    text-align: center;
    background: linear-gradient(90deg, #FF0000, #ff8c42);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.subtitle {
    text-align: center;
    font-size: 18px;
    color: gray;
}
</style>
""", unsafe_allow_html=True)

# ===============================
# LOAD MODEL (Keras 3 Safe)
# ===============================
@st.cache_resource
def load_resources():
    try:
        # Rebuild architecture exactly as trained
        model = tf.keras.Sequential([
            tf.keras.layers.Embedding(VOCAB_SIZE, 128, input_length=MAX_LEN),
            tf.keras.layers.LSTM(128, return_sequences=True),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.LSTM(64),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])

        model.build(input_shape=(None, MAX_LEN))

        # Load weights only
        model.load_weights(MODEL_PATH)

    except Exception as e:
        st.error(f"Model loading failed: {e}")
        st.stop()

    try:
        with open(TOKENIZER_PATH) as f:
            tokenizer = tokenizer_from_json(f.read())
    except Exception as e:
        st.error(f"Tokenizer loading failed: {e}")
        st.stop()

    return model, tokenizer


rnn_model, tokenizer = load_resources()

# ===============================
# FUNCTIONS
# ===============================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    return text

def rnn_predict(text):
    text = clean_text(text)
    seq = tokenizer.texts_to_sequences([text])
    pad = pad_sequences(seq, maxlen=MAX_LEN)
    prob = rnn_model.predict(pad, verbose=0)[0][0]

    label = "Real News" if prob > 0.5 else "Fake News"
    confidence = prob if prob > 0.5 else (1 - prob)
    return label, confidence

def gemini_predict(text, api_key):
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("models/gemini-2.5-flash")

    prompt = f"""
You are a professional fact-checking assistant.

Classify the news as REAL or FAKE.

Respond ONLY in this format:
Label: REAL or FAKE
Explanation: 2-3 lines explaining why.

News:
{text}
"""

    response = model.generate_content(prompt)
    return response.text.strip()

def parse_gemini_output(output):
    label = "Unknown"
    explanation = output

    lines = output.split("\n")
    for line in lines:
        if "Label:" in line:
            label = line.replace("Label:", "").strip()
        if "Explanation:" in line:
            explanation = line.replace("Explanation:", "").strip()

    return label.upper(), explanation

# ===============================
# UI
# ===============================
st.markdown('<div class="main-title">Fake News Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Hybrid AI: Deep Learning + Gemini AI</div>', unsafe_allow_html=True)
st.divider()

with st.expander("Add Gemini API Key (Optional)"):
    user_api_key = st.text_input(
        "Enter your Gemini API Key",
        type="password",
        help="Get your key from Google AI Studio"
    )

news_text = st.text_area(
    "Paste News Article Below",
    height=250,
    placeholder="Paste full article for best results..."
)

if st.button("Analyze News", use_container_width=True):

    if news_text.strip() == "":
        st.warning("Please enter news content.")
    else:
        with st.spinner("Analyzing content..."):

            rnn_label, rnn_conf = rnn_predict(news_text)

            gemini_result = None
            if user_api_key:
                try:
                    raw_output = gemini_predict(news_text, user_api_key)
                    gemini_label, gemini_explanation = parse_gemini_output(raw_output)
                    gemini_result = (gemini_label, gemini_explanation)
                except Exception as e:
                    gemini_result = ("ERROR", str(e))

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            with st.container(border=True):
                st.subheader("RNN Model Result")

                if rnn_label == "Real News":
                    st.success("REAL NEWS")
                else:
                    st.error("FAKE NEWS")

                st.progress(int(rnn_conf * 100))
                st.metric("Confidence", f"{rnn_conf:.2%}")

        with col2:
            with st.container(border=True):
                st.subheader("Gemini AI Analysis")

                if gemini_result:
                    label, explanation = gemini_result

                    if "REAL" in label:
                        st.success("REAL")
                    elif "FAKE" in label:
                        st.error("FAKE")
                    else:
                        st.info(label)

                    st.markdown("### Explanation")
                    st.write(explanation)

                else:
                    st.info("Gemini not enabled. Add API key above.")

st.divider()
st.caption("Built with TensorFlow 2.15 | Keras 3 Safe Deployment")