"""
Module 1: Resume Text Extraction, Preprocessing & Entity Extraction
Course: BAXI 3413 Natural Language Processing
Description:
    Extracts raw text from PDF, DOCX, and TXT resume files, normalizes text
    for both Named Entity Recognition (NER) and ML classification (TF-IDF),
    and extracts candidate contact details, organizations, and domain skills.
"""

import os
import re
import fitz  # PyMuPDF
import docx
import nltk
import spacy
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure required NLTK datasets are available
for resource in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

# Load spaCy English model for Named Entity Recognition (NER)
try:
    nlp = spacy.load("en_core_web_sm")
except OSError as exc:
    raise RuntimeError(
        "spaCy model 'en_core_web_sm' not found. "
        "Run: python -m spacy download en_core_web_sm"
    ) from exc

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

# Cross-industry skill dictionary aligned with common resume categories
# (IT, Data Science, Engineering, Finance, HR, Healthcare, Business, Design)
SKILL_KEYWORDS = {
    # Programming & Data
    "python", "java", "c++", "c#", "javascript", "typescript", "sql", "r",
    "html", "css", "react", "node.js", "django", "flask", "fastapi", "git",
    "docker", "kubernetes", "aws", "azure", "gcp", "linux", "machine learning",
    "deep learning", "natural language processing", "nlp", "computer vision",
    "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy", "power bi",
    "tableau", "data analysis", "data visualization", "cybersecurity",
    # Engineering & Manufacturing
    "autocad", "solidworks", "matlab", "plc", "quality assurance",
    "lean manufacturing", "six sigma", "cad", "circuit design", "project engineering",
    # Finance, Accounting & Business
    "accounting", "financial analysis", "bookkeeping", "auditing", "taxation",
    "budgeting", "forecasting", "quickbooks", "sap", "erp", "microsoft excel",
    "excel", "financial reporting", "risk management", "sales", "marketing",
    "seo", "digital marketing", "crm", "customer service", "supply chain",
    # HR, Education & Healthcare
    "recruitment", "talent acquisition", "onboarding", "employee relations",
    "payroll", "hris", "performance management", "training", "curriculum development",
    "classroom management", "patient care", "clinical research", "emr",
    # Management & Soft Skills
    "project management", "agile", "scrum", "leadership", "communication",
    "problem solving", "teamwork", "strategic planning", "negotiation"
}


def extract_text_from_pdf(file_path: str) -> str:
    """
    Extracts text from a PDF file using PyMuPDF with reading-order sorting
    to handle multi-column resume layouts cleanly.
    """
    text_chunks = []
    with fitz.open(file_path) as doc:
        for page in doc:
            # sort=True orders text blocks top-to-bottom, left-to-right
            page_text = page.get_text("text", sort=True)
            if page_text:
                text_chunks.append(page_text)
    return "\n".join(text_chunks).strip()


def extract_text_from_docx(file_path: str) -> str:
    """
    Extracts text from both standard paragraphs and layout tables in a DOCX file.
    """
    doc = docx.Document(file_path)
    text_chunks = []

    for para in doc.paragraphs:
        if para.text.strip():
            text_chunks.append(para.text.strip())

    # Many resume templates arrange columns inside invisible Word tables
    for table in doc.tables:
        for row in table.rows:
            row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_text:
                text_chunks.append(" | ".join(dict.fromkeys(row_text)))

    return "\n".join(text_chunks).strip()


def extract_text_from_file(file_path: str) -> str:
    """
    Unified file reader supporting .pdf, .docx, and .txt uploads.
    Raises ValueError for unsupported extensions or empty/scanned PDFs.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        raw_text = extract_text_from_pdf(file_path)
    elif ext == ".docx":
        raw_text = extract_text_from_docx(file_path)
    elif ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            raw_text = f.read().strip()
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Please upload PDF, DOCX, or TXT.")

    if len(raw_text) < 30:
        raise ValueError(
            "Extracted text is too short or empty. If this is a scanned image PDF, "
            "please upload a text-based PDF or DOCX file."
        )

    return raw_text


def clean_text_for_ml(raw_text: str) -> str:
    """
    Normalizes text for TF-IDF / ML classification:
    lowercases, strips URLs/emails/non-alphabetic noise, removes stopwords,
    and lemmatizes tokens.
    """
    text = raw_text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)          # Remove URLs
    text = re.sub(r"\S+@\S+", " ", text)                   # Remove emails
    text = re.sub(r"[^a-z\s]", " ", text)                  # Keep letters & spaces
    text = re.sub(r"\s+", " ", text).strip()

    tokens = [
        LEMMATIZER.lemmatize(tok)
        for tok in text.split()
        if tok not in STOP_WORDS and len(tok) > 2
    ]
    return " ".join(tokens)


def clean_text_for_nlp(raw_text: str) -> str:
    """
    Lightly cleans text while preserving capitalization and sentence punctuation
    for spaCy NER, sentence embeddings, and extractive summarization.
    """
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\xff]", " ", raw_text)
    text = re.sub(r"[•●▪■◆►★]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_resume_entities(raw_text: str) -> dict:
    """
    Extracts structured candidate information from raw resume text:
    - Contact details (emails, phone numbers)
    - Detected domain skills (via exact word-boundary matching)
    - Organizations / Institutions (via spaCy NER)
    - Basic word & sentence statistics
    """
    nlp_text = clean_text_for_nlp(raw_text)

    # 1. Regex extraction for contact information
    emails = list(set(re.findall(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", nlp_text)))
    phones = list(set(re.findall(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{4}", nlp_text)))

    # 2. Skill matching using word boundaries (prevents 'r' matching inside 'resume')
    lower_text = nlp_text.lower()
    detected_skills = []
    for skill in sorted(SKILL_KEYWORDS):
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, lower_text):
            detected_skills.append(skill.title() if len(skill) > 3 else skill.upper())

    # 3. spaCy Named Entity Recognition (limit to first 15,000 chars for speed)
    doc = nlp(nlp_text[:15000])
    organizations = []
    locations = []
    for ent in doc.ents:
        cleaned_ent = ent.text.strip().replace("\n", " ")
        if len(cleaned_ent) < 2:
            continue
        if ent.label_ == "ORG" and cleaned_ent not in organizations:
            organizations.append(cleaned_ent)
        elif ent.label_ == "GPE" and cleaned_ent not in locations:
            locations.append(cleaned_ent)

    return {
        "emails": emails,
        "phones": [p.strip() for p in phones if len(re.sub(r"\D", "", p)) >= 8][:3],
        "skills": detected_skills,
        "organizations": organizations[:10],
        "locations": locations[:5],
        "word_count": len(nlp_text.split()),
        "ml_clean_text": clean_text_for_ml(raw_text),
        "nlp_clean_text": nlp_text,
    }


def parse_resume(file_path: str) -> dict:
    """End-to-end helper: extracts text from a file and returns structured entities."""
    raw_text = extract_text_from_file(file_path)
    result = extract_resume_entities(raw_text)
    result["raw_text"] = raw_text
    return result


# --- Quick Local Test ---
if __name__ == "__main__":
    import pandas as pd

    # Test 1: Check cleaning & entity extraction on the first row of Resume.csv
    csv_path = "Resume.csv"  # Update path to where you saved snehaanbhawal/resume-dataset
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        sample_row = df.iloc[0]
        parsed = extract_resume_entities(sample_row["Resume_str"])
        print(f"Sample Category: {sample_row['Category']}")
        print(f"Word Count:      {parsed['word_count']}")
        print(f"Detected Skills: {parsed['skills'][:12]}")
        print(f"Organizations:   {parsed['organizations'][:5]}")
        print(f"ML Text Preview: {parsed['ml_clean_text'][:120]}...")
    else:
        print("Place Resume.csv in the working directory or pass a sample PDF path to test.")
