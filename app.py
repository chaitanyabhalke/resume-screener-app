import streamlit as st
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load API key
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Page config
st.set_page_config(page_title="AI Resume Screener", page_icon="📄", layout="centered")

# Custom CSS
st.markdown("""
<style>
    .stApp { background-color: #0f1117; }
    .stTextArea textarea {
        background-color: #1e2130 !important;
        color: #e5e7eb !important;
        border: 1px solid #2d3150 !important;
        border-radius: 10px !important;
    }
    .stButton button {
        background: linear-gradient(90deg, #a855f7, #3b82f6) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.6rem 2rem !important;
        font-weight: 600 !important;
        width: 100% !important;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown("""
<div style="text-align:center; padding: 1rem 0 2rem 0;">
    <h1 style="font-size:2.5rem; font-weight:700; background: linear-gradient(90deg, #a855f7, #3b82f6); -webkit-background-clip:text; -webkit-text-fill-color:transparent; display:inline-block;">
        📄 AI Resume Screener
    </h1>
    <p style="color:#9ca3af; font-size:1rem; margin-top:0.5rem;">
        Paste your resume and job description to get your match score and AI feedback
    </p>
</div>
""", unsafe_allow_html=True)

# Preprocessing function
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

# Input fields
resume_text = st.text_area("📋 Paste Your Resume Here", height=250)
jd_text = st.text_area("💼 Paste Job Description Here", height=250)

analyze_button = st.button("🔍 Analyze")

if analyze_button:
    if not resume_text or not jd_text:
        st.warning("Please paste both your resume and job description!")
    else:
        # Preprocess
        processed_resume = preprocess(resume_text)
        processed_jd = preprocess(jd_text)
        processed_resume = processed_resume.replace('mysql', 'sql')

        # TF-IDF + Cosine Similarity
        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform([processed_resume, processed_jd])
        score = cosine_similarity(vectors[0], vectors[1])[0][0] * 100

        # Display score
        st.markdown(f"""
        <div style="background:#1e2130; border:1px solid #2d3150; border-radius:12px; padding:1.5rem; margin:1rem 0; text-align:center;">
            <p style="color:#9ca3af; margin:0; font-size:0.9rem;">Match Score</p>
            <h2 style="background: linear-gradient(90deg, #a855f7, #3b82f6); -webkit-background-clip:text; -webkit-text-fill-color:transparent; font-size:3rem; margin:0.3rem 0; display:inline-block;">
                {score:.1f}%
            </h2>
        </div>
        """, unsafe_allow_html=True)

        # Keyword gap analysis
        junk_words = set(['experience', 'working', 'knowledge', 'ability', 'skill',
                         'strong', 'good', 'work', 'use', 'used', 'using', 'year',
                         'years', 'etc', 'also', 'well', 'plus', 'must', 'required'])

        resume_words = set(processed_resume.split())
        jd_words = set(processed_jd.split())
        missing = jd_words - resume_words - junk_words
        missing = [w for w in missing if len(w) > 3]

        st.markdown("""
        <div style="background:#1e2130; border:1px solid #2d3150; border-radius:12px; padding:1.5rem; margin:1rem 0;">
            <h4 style="color:#a855f7; margin:0 0 0.8rem 0;">🔍 Missing Keywords</h4>
        """, unsafe_allow_html=True)
        st.write(", ".join(sorted(missing)) if missing else "No major keywords missing!")
        st.markdown("</div>", unsafe_allow_html=True)

        # Gemini AI Feedback
        st.markdown("""
        <div style="background:#1e2130; border:1px solid #2d3150; border-radius:12px; padding:1.5rem; margin:1rem 0;">
            <h4 style="color:#3b82f6; margin:0 0 0.8rem 0;">🤖 AI Feedback</h4>
        """, unsafe_allow_html=True)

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
            st.write(response.text)

        st.markdown("</div>", unsafe_allow_html=True)