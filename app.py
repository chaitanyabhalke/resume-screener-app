import streamlit as st
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai
import os

# ── API KEY (works both locally and on Streamlit Cloud) ──
try:
    api_key = st.secrets["GEMINI_API_KEY"]
except:
    api_key = os.getenv("GEMINI_API_KEY", "")

if api_key:
    genai.configure(api_key=api_key)

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

st.set_page_config(page_title="AI Resume Screener", page_icon="📄", layout="centered")

st.markdown("""
<style>
    .stApp { background-color: #020008; }
    .stTextArea textarea {
        background-color: rgba(0,0,0,0.5) !important;
        color: rgba(0,255,200,0.7) !important;
        border: 1px solid rgba(0,255,200,0.15) !important;
        border-radius: 4px !important;
        font-family: monospace !important;
    }
    .stButton button {
        width: 100% !important;
        background: transparent !important;
        border: 1px solid #00ffe0 !important;
        border-radius: 4px !important;
        color: #00ffe0 !important;
        font-weight: 600 !important;
        letter-spacing: 0.1em !important;
        text-transform: uppercase !important;
    }
    .stButton button:hover {
        background: rgba(0,255,200,0.05) !important;
    }
    #MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="background:#020008; padding: 1rem 0 0.5rem 0;">
  <p style="text-align:center; font-size:2rem; font-weight:700; color:#00ffe0;
    text-shadow: 0 0 20px rgba(0,255,224,0.6); letter-spacing:0.05em; margin:0;">
    AI Resume Screener
  </p>
  <p style="text-align:center; color:rgba(0,255,200,0.35); font-size:0.75rem;
    letter-spacing:0.12em; text-transform:uppercase; margin-top:0.3rem;">
    TF-IDF + Gemini 2.5 Flash
  </p>
</div>
""", unsafe_allow_html=True)

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

st.markdown('<p style="color:#00ffe0; font-size:0.72rem; letter-spacing:0.15em; text-transform:uppercase; margin-bottom:0.3rem;">// Resume Input</p>', unsafe_allow_html=True)
resume_text = st.text_area("", height=200, key="resume", placeholder="Paste your resume here...")

st.markdown('<p style="color:#00ffe0; font-size:0.72rem; letter-spacing:0.15em; text-transform:uppercase; margin-bottom:0.3rem;">// Job Description</p>', unsafe_allow_html=True)
jd_text = st.text_area("", height=200, key="jd", placeholder="Paste job description here...")

analyze_button = st.button("Run Analysis")

if analyze_button:
    if not resume_text or not jd_text:
        st.warning("Please paste both your resume and job description!")
    else:
        processed_resume = preprocess(resume_text)
        processed_jd = preprocess(jd_text)
        processed_resume = processed_resume.replace('mysql', 'sql')

        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform([processed_resume, processed_jd])
        score = cosine_similarity(vectors[0], vectors[1])[0][0] * 100

        st.markdown(f"""
        <div style="border:1px solid rgba(0,255,200,0.3); border-radius:4px; padding:1.5rem;
            text-align:center; margin:1rem 0; background:rgba(0,255,200,0.03); position:relative;">
            <div style="position:absolute; top:0; left:0; width:40px; height:2px; background:#00ffe0;"></div>
            <p style="color:rgba(0,255,200,0.35); font-size:0.72rem; letter-spacing:0.12em;
                text-transform:uppercase; margin:0 0 0.3rem 0;">Match Score</p>
            <p style="font-size:3rem; font-weight:700; color:#00ffe0; font-family:monospace;
                text-shadow: 0 0 20px rgba(0,255,224,0.8); margin:0; line-height:1.1;">
                {score:.1f}%
            </p>
        </div>
        """, unsafe_allow_html=True)

        junk_words = set(['experience', 'working', 'knowledge', 'ability', 'skill',
                         'strong', 'good', 'work', 'use', 'used', 'using', 'year',
                         'years', 'etc', 'also', 'well', 'plus', 'must', 'required'])
        resume_words = set(processed_resume.split())
        jd_words = set(processed_jd.split())
        missing = jd_words - resume_words - junk_words
        missing = [w for w in missing if len(w) > 3]

        pills = " ".join([f'<span style="display:inline-block; background:transparent; border:1px solid rgba(0,255,200,0.3); color:rgba(0,255,200,0.7); border-radius:2px; padding:2px 8px; font-size:0.72rem; margin:3px; font-family:monospace;">{w}</span>' for w in sorted(missing)])

        st.markdown(f"""
        <div style="border:1px solid rgba(0,255,200,0.2); border-radius:4px; padding:1.2rem;
            margin:1rem 0; background:rgba(0,255,200,0.03); position:relative;">
            <div style="position:absolute; top:0; left:0; width:40px; height:2px; background:#00ffe0;"></div>
            <p style="color:#00ffe0; font-size:0.72rem; letter-spacing:0.15em;
                text-transform:uppercase; margin:0 0 0.8rem 0;">// Missing Keywords</p>
            <div>{pills if missing else '<span style="color:rgba(0,255,200,0.5); font-family:monospace; font-size:0.82rem;">No major keywords missing</span>'}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style="border:1px solid rgba(0,255,200,0.2); border-radius:4px; padding:1.2rem;
            margin:1rem 0; background:rgba(0,255,200,0.03); position:relative;">
            <div style="position:absolute; top:0; left:0; width:40px; height:2px; background:#00ffe0;"></div>
            <p style="color:#00ffe0; font-size:0.72rem; letter-spacing:0.15em;
                text-transform:uppercase; margin:0 0 0.8rem 0;">// AI Feedback</p>
        """, unsafe_allow_html=True)

        if not api_key:
            st.error("No API key found. Add GEMINI_API_KEY to Streamlit Secrets.")
        else:
            with st.spinner("Generating AI feedback..."):
                model = genai.GenerativeModel("models/gemini-2.5-flash")
                prompt = f"""
You are an expert HR consultant. Analyze this resume against the job description.
Resume: {resume_text}
Job Description: {jd_text}
Match Score: {score:.2f}%
Missing Keywords: {', '.join(missing)}
Give specific feedback on:
1. Key strengths of this resume for this role
2. Critical gaps that need to be addressed
3. Specific recommendations to improve the match score
Keep it concise and actionable.
"""
                response = model.generate_content(prompt)
                st.markdown(f'<p style="color:rgba(0,255,200,0.6); font-family:monospace; font-size:0.82rem; line-height:1.6;">{response.text}</p>', unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)