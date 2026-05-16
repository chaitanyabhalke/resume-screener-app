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
load_dotenv()
genai.configure(api_key=os.getenv("AIzaSyA7o53nXFYR0X5MjmRdQvp0RdguCTE5U5k"))

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Page config
st.set_page_config(page_title="AI Resume Screener", page_icon="📄")
st.title("📄 AI Resume Screener")
st.write("Paste your resume and job description below to get your match score and AI feedback.")

# Input fields
resume_text = st.text_area("📋 Paste Your Resume Here", height=250)
jd_text = st.text_area("💼 Paste Job Description Here", height=250)

analyze_button = st.button("🔍 Analyze")

# Preprocessing function
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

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
        st.subheader(f"✅ Match Score: {score:.2f}%")
        # Keyword gap analysis
        junk_words = set(['experience', 'working', 'knowledge', 'ability', 'skill',
                         'strong', 'good', 'work', 'use', 'used', 'using', 'year',
                         'years', 'etc', 'also', 'well', 'plus', 'must', 'required'])
        
        resume_words = set(processed_resume.split())
        jd_words = set(processed_jd.split())
        missing = jd_words - resume_words - junk_words
        missing = [w for w in missing if len(w) > 3]

        st.subheader("🔍 Missing Keywords")
        st.write(", ".join(sorted(missing)) if missing else "No major keywords missing!")

        # Gemini AI Feedback
        st.subheader("🤖 AI Feedback")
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