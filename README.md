# 🧭 AI-Powered Resume & JD Analyzer (Recruiter Tool)

A Streamlit-based application that helps **recruiters, hiring managers, and students** by comparing multiple resumes against a given Job Description (JD).  

It automatically **extracts keywords, calculates similarity scores, identifies missing skills**, and **ranks candidates** — all in one dashboard.  

---

## 🚀 Features
- 📂 Upload **50+ Resumes (PDFs)** at once  
- 📋 Paste a **Job Description (JD)**  
- 🧮 Calculates:
  - **Cosine Similarity %** (Resume ↔ JD)  
  - **Keyword Match %** (skills present vs missing)  
  - **Composite Score** (weighted ranking)  
- 🔎 Shows **Present & Missing Skills** for each resume  
- 📊 Ranked Candidate Table (sortable)  
- 💾 Export results as **CSV** or **Excel**  

---

## 🛠️ Tech Stack
- **Frontend & UI**: Streamlit  
- **Backend**: Python  
- **Libraries**:  
  - NLP: `nltk`, `scikit-learn (TF-IDF)`  
  - Data Handling: `pandas`  
  - PDF Processing: `PyPDF2`  
  - Export: `openpyxl`  

---

#Use it

Upload multiple resume PDFs

Paste a Job Description

Hit Analyze & Rank 🚀

#📊 Example Output

Ranked candidates by Score

Highlighted missing keywords

Downloadable Excel/CSV results

#🔮 Roadmap

 OCR for scanned resumes

 Section-weighting (Skills > Experience > Summary)

 Named Entity Recognition for Skills (spaCy)

 Deploy on Streamlit Cloud

#🙌 Author

#👤 Aryan Sunil

#📂 Check more projects on my GitHub
