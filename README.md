# 📄 AI Resume Screener

An AI-powered resume screening web application that analyzes how well 
your resume matches a job description — giving you a match score, 
missing keywords, and actionable AI feedback.

## 🚀 Live App
👉 https://resume-screener-cbhalke.streamlit.app

## 📌 Features
- **Match Score** — TF-IDF vectorization + Cosine Similarity to compute 
  how closely your resume matches the job description
- **Keyword Gap Analysis** — identifies important keywords present in 
  the JD but missing from your resume
- **AI Feedback** — Google Gemini 2.5 Flash generates intelligent, 
  actionable feedback on your resume's strengths and gaps

## 🛠️ Tech Stack
- Python
- Streamlit
- Scikit-learn (TF-IDF, Cosine Similarity)
- NLTK (tokenization, lemmatization, stopword removal)
- Google Gemini API

## 💡 How It Works
1. Paste your resume text
2. Paste the job description
3. Click Analyze
4. Get your match score, missing keywords, and AI feedback instantly

## ⚠️ Known Limitation
TF-IDF matches exact words only — contextually similar words 
("proficient" vs "skilled") don't contribute to the score. 
This is a known limitation of bag-of-words models, addressed 
in future versions using word embeddings.

## 🔐 Setup (Local)
1. Clone the repo
2. Create a `.env` file with your `GEMINI_API_KEY`
3. Run `pip install -r requirements.txt`
4. Run `streamlit run app.py`
