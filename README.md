# Intelligent Resume Analyzer & ATS Job Matcher

**Course:** BAXI 3413 Natural Language Processing — Semester 1, Session 2026/2027  
**Faculty:** Faculty of Artificial Intelligence and Cyber Security, Universiti Teknikal Malaysia Melaka (UTeM)  
**Group Name:** [Insert Group Name]  
**Members:** [Member 1], [Member 2], [Member 3], [Member 4]

---

## 1. Overview

This Gradio web portal automates resume screening and job-fit analysis using classical and neural NLP techniques. It supports two primary workflows alongside an interactive portal assistant:

- **Resume Analyzer:** Extracts text from `.pdf`, `.docx`, or `.txt` resumes; identifies emails, phone numbers, skills, organizations, and locations; and generates a 3–4 sentence TF-IDF extractive executive summary.
- **ATS Job Matcher:** Computes a transparent 0–100% hybrid ATS match score (**70% `all-MiniLM-L6-v2` semantic similarity + 30% exact skill coverage**, with a 100% semantic fallback if no tracked skills appear in the job description) and lists matched vs. missing skills.
- **Portal Assistant (Chatbot):** Answers common questions about the system, explains the user's latest match results dynamically, and redirects users across portal tabs (`Home`, `Resume Analyzer`, `ATS Job Matcher`, `About`).

All inference runs locally on CPU after the initial one-time model downloads—no paid external LLM API keys are required.

---

## 2. Project Folder Structure

```text
Program Code/
├── app.py                          # Multi-tab Gradio web portal (entry point)
├── requirements.txt                # Python package dependencies
├── README.md                       # System manual (this file)
├── sample_resume_data_analyst.pdf  # Sample resume for quick testing
└── src/
    ├── __init__.py                 # Marks src/ as a Python package
    ├── parser.py                   # Multi-format extraction, cleaning, regex & spaCy NER
    ├── matcher.py                  # MiniLM embeddings, skill-gap analysis & TF-IDF summary
    └── chatbot.py                  # FAQ intent routing, session Q&A & tab redirection
```

*(Note: If your submission folder also includes the standalone `src/classifier.py` and `models/` artifacts from earlier model-comparison experiments, keep them documented under Section 6 below; otherwise omit them from this tree.)*

---

## 3. System Requirements

- **Python:** Python 3.10 or 3.11 recommended (Python 3.12+ generally works depending on installed `spacy` / PyTorch wheels)
- **Operating System:** Windows 10/11, macOS, or Linux
- **Hardware:** 8 GB RAM recommended (CPU-only works; GPU not required)
- **Disk Space:** ~1.5–2 GB free (for PyTorch, `sentence-transformers`, `all-MiniLM-L6-v2`, and `en_core_web_sm`)
- **Internet Connection:** Needed **once** during installation and first launch to download packages, NLTK corpora, spaCy model, and the Hugging Face embedding model

---

## 4. Installation & Setup

Open a terminal inside the project root folder (the folder containing `app.py` and `src/`).

### Step 1: Create and activate a virtual environment (recommended)

**Windows (PowerShell):**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install Python dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3: Download the spaCy English NER model

```bash
python -m spacy download en_core_web_sm
```

*(NLTK corpora — `stopwords`, `wordnet`, and `omw-1.4` — are downloaded automatically on the first import of `src/parser.py`.)*

---

## 5. Running the Application

From the project root directory (with the virtual environment activated):

```bash
python app.py
```

- On the **first run**, `sentence-transformers` downloads `all-MiniLM-L6-v2` from Hugging Face and caches it locally (typically takes 30–90 seconds depending on internet speed).
- Once ready, open the local URL printed in the terminal (typically `http://127.0.0.1:7860`) in your web browser.

### Quick Verification Steps
1. On **Home**, click *"Where can I upload my resume?"* in the right-hand **Portal Assistant** — confirm the portal jumps to **Resume Analyzer**.
2. Upload `sample_resume_data_analyst.pdf` and click **Analyze Resume** — verify contacts, skills, NER entities, and summary appear.
3. Click *"Where do I paste a job description?"* — confirm **ATS Job Matcher** opens with the active resume carried over.
4. Click **Load Sample JD** → **Run ATS Match** — verify the ATS score bar, breakdown, and matched/missing skill pills display properly.
5. Click *"What skills am I missing?"* in the chatbot — confirm it replies with your actual score and missing skills.

---

~~## 6. Optional: Standalone Classifier Training (`src/classifier.py`)~~

If `src/classifier.py` is included in your code folder:
1. Download the dataset from Kaggle: `snehaanbhawal/resume-dataset` (`Resume.csv`).
2. Uncomment `pandas`, `joblib`, and `matplotlib` in `requirements.txt` and run `pip install -r requirements.txt`.
3. Place `Resume.csv` at the path specified at the bottom of `src/classifier.py` and run `python -m src.classifier` from the project root to train/compare models and regenerate `models/` artifacts.

---

## 7. Common Issues & Troubleshooting

| Issue / Error | Likely Cause | Fix |
| :--- | :--- | :--- |
| `OSError: Can't find model 'en_core_web_sm'` | spaCy language model not downloaded | Run `python -m spacy download en_core_web_sm` |
| `ModuleNotFoundError: No module named 'src'` | Command run from the wrong folder or missing `src/__init__.py` | `cd` into the root folder containing `app.py` and run `python app.py`; confirm `src/__init__.py` exists |
| `No module named 'fitz'` or `'docx'` | Missing/wrongly named packages | Run `pip install PyMuPDF python-docx` |
| `ipywidgets` error | Running code inside Jupyter Notebook instead of terminal | Run `python app.py` in terminal, or install `pip install ipywidgets` if testing in notebooks |
| `Extracted text is too short or empty` | Uploaded PDF is scanned/image-only | Upload a text-based `.pdf`, `.docx`, or `.txt` file |
| First launch appears stuck | Downloading `all-MiniLM-L6-v2` / NLTK data | Keep terminal open and wait for download to finish (one-time) |

---

## 8. Known Limitations

- **Scanned/Image PDFs:** Optical Character Recognition (OCR, e.g., `pytesseract`) is not integrated; image-only PDFs raise a clear validation error.
- **General-Purpose NER:** `en_core_web_sm` is not fine-tuned on resumes, so capitalized section headers or software tools can occasionally appear under Organizations or Locations.
- **Curated Skill Vocabulary:** Skill-gap badges track keywords listed in `SKILL_KEYWORDS`; unlisted niche tools are still captured through `all-MiniLM-L6-v2` semantic similarity.
