import io
import re
import os
import string
import datetime as dt
from typing import List, Tuple

import pandas as pd
import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import nltk
def _ensure_nltk():
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")
_ensure_nltk()

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

STOP_WORDS = set(stopwords.words("english"))
PUNCT_TABLE = str.maketrans("", "", string.punctuation)

# ---------------- Helpers ----------------
def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from PDF bytes using PyPDF2. Returns empty string for unreadable files."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception:
        return ""
    text_parts = []
    for page in reader.pages:
        try:
            text_parts.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join(text_parts)

def clean_text(text: str) -> str:
    """Lowercase, remove punctuation, collapse whitespace."""
    if not text:
        return ""
    text = text.lower()
    text = text.translate(PUNCT_TABLE)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text: str) -> List[str]:
    """Simple tokenization removing stopwords; not used in main flow but handy."""
    if not text:
        return []
    return [w for w in word_tokenize(text) if w.isalnum() and w not in STOP_WORDS]

def top_tfidf_terms(text: str, top_n: int = 30, ngram=(1,2)) -> List[str]:
    """Extract top-N TF-IDF terms (unigrams/bigrams by default) from a single text."""
    if not text.strip():
        return []
    vect = TfidfVectorizer(ngram_range=ngram, stop_words="english")
    X = vect.fit_transform([text])
    features = vect.get_feature_names_out()
    weights = X.toarray()[0]
    pairs = list(zip(features, weights))
    pairs.sort(key=lambda x: x[1], reverse=True)
    return [t for t,_ in pairs[:top_n]]

def jd_resume_similarity(resume_text: str, jd_text: str, ngram=(1,2)) -> float:
    """Compute cosine similarity (0..1) between resume and JD using TF-IDF."""
    if not resume_text or not jd_text:
        return 0.0
    vect = TfidfVectorizer(ngram_range=ngram, stop_words="english")
    X = vect.fit_transform([resume_text, jd_text])
    sim = cosine_similarity(X[0:1], X[1:2])[0][0]
    return float(sim)

def keyword_overlap(jd_keywords: List[str], resume_text: str) -> Tuple[List[str], List[str]]:
    """Return present and missing JD keywords via substring presence in the cleaned resume_text."""
    present, missing = [], []
    haystack = f" {resume_text} "
    for kw in jd_keywords:
        if f" {kw} " in haystack or kw in haystack:
            present.append(kw)
        else:
            missing.append(kw)
    # unique while preserving order
    seen = set(); pres_u = []
    for p in present:
        if p not in seen:
            pres_u.append(p); seen.add(p)
    seen = set(); miss_u = []
    for m in missing:
        if m not in seen:
            miss_u.append(m); seen.add(m)
    return pres_u, miss_u

def score_candidate(similarity: float, match_pct: float, w_sim: float, w_kw: float) -> float:
    """Compute composite score from similarity (0..1) and match_pct (0..100). Weights should sum to 1."""
    return (similarity*100.0)*w_sim + (match_pct)*w_kw

# ---------------- UI ----------------
st.set_page_config(page_title="AI Recruiter: Resume ↔ JD Ranker", page_icon="🧭", layout="wide")
st.title("🧭 AI-Powered Resume & JD Analyzer (Recruiter Tool)")
st.caption("Upload many resumes and a Job Description. The app ranks candidates, shows missing skills, and exports results.")

with st.sidebar:
    st.header("⚙️ Settings")
    topn = st.slider("Top JD keywords (TF-IDF)", 10, 60, 30, step=5)
    ngram_choice = st.selectbox("N-grams", ["Unigrams+Bigrams", "Unigrams only"], index=0)
    ngram = (1,2) if ngram_choice=="Unigrams+Bigrams" else (1,1)
    st.markdown("---")
    st.subheader("Scoring Weights")
    w_sim = st.slider("Weight: Cosine Similarity", 0.0, 1.0, 0.6, 0.05)
    w_kw  = st.slider("Weight: Keyword Match %", 0.0, 1.0, 0.4, 0.05)
    if abs((w_sim + w_kw) - 1.0) > 1e-9:
        st.warning("Weights should sum to 1. We will renormalize.")
    st.markdown("---")
    show_details = st.checkbox("Show details for each candidate", value=False)

col1, col2 = st.columns([1,1])

with col1:
    st.subheader("1) Upload Resumes (PDF, multiple)")
    uploads = st.file_uploader("Drag & drop or Browse", type=["pdf"], accept_multiple_files=True, help="You can upload dozens at once.")
with col2:
    st.subheader("2) Paste Job Description")
    jd_text_raw = st.text_area("Job Description", height=260, placeholder="Paste the JD here...")

st.subheader("3) Run")
run = st.button("Analyze & Rank", type="primary", use_container_width=True)

if run:
    if not uploads or not jd_text_raw.strip():
        st.error("Please upload at least one resume PDF and paste a job description.")
    else:
        jd_clean = clean_text(jd_text_raw)
        if not jd_clean:
            st.error("Job description appears empty after cleaning. Please check.")
        else:
            jd_top = top_tfidf_terms(jd_clean, top_n=topn, ngram=ngram)
            results = []
            details_blocks = []

            # Renormalize weights if needed
            s = w_sim + w_kw
            if s <= 0:
                w_sim_n, w_kw_n = 0.6, 0.4
            else:
                w_sim_n, w_kw_n = w_sim/s, w_kw/s

            progress = st.progress(0.0, text="Processing resumes...")
            for i, f in enumerate(uploads, start=1):
                fname = f.name
                raw = f.read()
                r_text = extract_text_from_pdf(raw)
                r_clean = clean_text(r_text)

                sim = jd_resume_similarity(r_clean, jd_clean, ngram=ngram)
                present, missing = keyword_overlap(jd_top, r_clean)
                match_pct = (len(present)/max(1,len(jd_top)))*100.0
                score = score_candidate(sim, match_pct, w_sim_n, w_kw_n)

                results.append({
                    "file_name": fname,
                    "candidate": os.path.splitext(fname)[0],
                    "similarity_%": round(sim*100.0, 2),
                    "keyword_match_%": round(match_pct, 2),
                    "score": round(score, 2),
                    "present_keywords": ", ".join(present),
                    "missing_keywords": ", ".join(missing),
                })

                if show_details:
                    details_blocks.append((fname, present, missing))

                progress.progress(i/len(uploads), text=f"Processed {i}/{len(uploads)}")

            if not results:
                st.warning("No readable resumes found.")
            else:
                df = pd.DataFrame(results).sort_values("score", ascending=False).reset_index(drop=True)
                st.success(f"Analyzed {len(df)} resumes.")
                st.markdown("### 🏆 Ranked Candidates")
                st.dataframe(df[["candidate","file_name","score","similarity_%","keyword_match_%"]], use_container_width=True)

                # Downloads
                csv_bytes = df.to_csv(index=False).encode("utf-8")
                st.download_button("Download Results (CSV)", data=csv_bytes, file_name="ranked_candidates.csv", mime="text/csv", use_container_width=True)

                try:
                    import io
                    xbio = io.BytesIO()
                    with pd.ExcelWriter(xbio, engine="openpyxl") as writer:
                        df.to_excel(writer, index=False, sheet_name="results")
                    st.download_button("Download Results (Excel)", data=xbio.getvalue(), file_name="ranked_candidates.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
                except Exception:
                    st.info("Install 'openpyxl' to enable Excel export.")

                with st.expander("🔎 View Keywords & Missing per Candidate"):
                    st.dataframe(df[["candidate","present_keywords","missing_keywords"]], use_container_width=True)

                # JD keywords display
                st.markdown("### 📚 Top JD Keywords (by TF-IDF)")
                st.write(", ".join(jd_top) if jd_top else "—")

                # Optional verbose details
                if show_details and details_blocks:
                    st.markdown("---")
                    st.markdown("### Candidate Details")
                    for fname, pres, miss in details_blocks:
                        st.markdown(f"**{fname}**")
                        st.markdown(f"- Present: {', '.join(pres) if pres else '—'}")
                        st.markdown(f"- Missing: {', '.join(miss) if miss else '—'}")
                        st.markdown("")

st.markdown("---")
st.caption("Built with Streamlit, scikit-learn, NLTK, Pandas, and PyPDF2. For scanned PDFs, run OCR first.")
    