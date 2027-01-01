"""
Module 3: ATS Resume-to-Job Matcher, Skill Gap Analyzer & Extractive Summarizer
Course: BAXI 3413 Natural Language Processing
Description:
    Combines semantic similarity (SentenceTransformer 'all-MiniLM-L6-v2'),
    word-boundary skill-set intersection (reusing parser.py's SKILL_KEYWORDS),
    and classical TF-IDF extractive summarization into a single API contract
    for app.py and chatbot.py.
"""

import os
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from src.parser import SKILL_KEYWORDS, clean_text_for_nlp
except ImportError:
    from parser import SKILL_KEYWORDS, clean_text_for_nlp

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
_MODEL_CACHE: dict[str, SentenceTransformer] = {}

# Display formatting for common acronyms so skills render cleanly in Gradio
_ACRONYM_DISPLAY = {
    "sql": "SQL", "r": "R", "html": "HTML", "css": "CSS", "aws": "AWS",
    "gcp": "GCP", "nlp": "NLP", "plc": "PLC", "cad": "CAD", "sap": "SAP",
    "erp": "ERP", "seo": "SEO", "crm": "CRM", "hris": "HRIS", "emr": "EMR",
    "c++": "C++", "c#": "C#", "node.js": "Node.js", "power bi": "Power BI",
    "fastapi": "FastAPI", "pytorch": "PyTorch", "tensorflow": "TensorFlow",
    "javascript": "JavaScript", "typescript": "TypeScript", "autocad": "AutoCAD",
    "solidworks": "SolidWorks", "matlab": "MATLAB", "quickbooks": "QuickBooks",
}


def _format_skill(skill: str) -> str:
    key = skill.strip().lower()
    if key in _ACRONYM_DISPLAY:
        return _ACRONYM_DISPLAY[key]
    return key.title() if len(key) > 3 else key.upper()


def _extract_skills_from_text(text: str, skill_vocab: set[str] = SKILL_KEYWORDS) -> set[str]:
    """Extracts normalized lowercase skills using exact alphanumeric boundaries."""
    lower_text = clean_text_for_nlp(text).lower()
    found = set()
    for skill in skill_vocab:
        s = skill.strip().lower()
        pattern = r"(?<![a-z0-9])" + re.escape(s) + r"(?![a-z0-9])"
        if re.search(pattern, lower_text):
            found.add(s)
    return found


def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    """Loads and caches the SentenceTransformer model (downloads once on first run)."""
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def compute_ats_score(
    resume_text: str,
    jd_text: str,
    skill_match_pct: float | None = None,
    semantic_weight: float = 0.7,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> float:
    """
    Computes semantic similarity (0-100) via all-MiniLM-L6-v2 cosine similarity.
    If skill_match_pct is provided, blends semantic_weight * semantic + (1 - semantic_weight) * skill_match_pct.
    """
    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")
    if not jd_text or not jd_text.strip():
        raise ValueError("Job description text cannot be empty.")

    model = get_embedding_model(model_name)
    clean_resume = clean_text_for_nlp(resume_text)
    clean_jd = clean_text_for_nlp(jd_text)

    # Normalized embeddings make dot product equal to cosine similarity
    embeddings = model.encode([clean_resume, clean_jd], normalize_embeddings=True)
    raw_sim = float(np.dot(embeddings[0], embeddings[1]))
    semantic_pct = max(0.0, min(1.0, raw_sim)) * 100.0

    if skill_match_pct is None:
        return round(semantic_pct, 2)

    hybrid_score = (semantic_weight * semantic_pct) + ((1.0 - semantic_weight) * skill_match_pct)
    return round(max(0.0, min(100.0, hybrid_score)), 2)


def analyze_skill_gap(
    resume_skills: list[str],
    jd_text: str,
    skill_vocab: set[str] = SKILL_KEYWORDS,
) -> dict:
    """
    Extracts target skills from the JD and compares them against parsed resume skills.
    """
    resume_set = {s.strip().lower() for s in resume_skills if s and s.strip()}
    jd_set = _extract_skills_from_text(jd_text, skill_vocab)

    matched = sorted(resume_set & jd_set)
    missing = sorted(jd_set - resume_set)

    if jd_set:
        skill_match_pct = round((len(matched) / len(jd_set)) * 100.0, 2)
    else:
        skill_match_pct = None  # Signals fallback to 100% semantic scoring

    return {
        "jd_skills": [_format_skill(s) for s in sorted(jd_set)],
        "matched_skills": [_format_skill(s) for s in matched],
        "missing_skills": [_format_skill(s) for s in missing],
        "skill_match_percentage": skill_match_pct,
    }


def _split_resume_sentences(resume_text: str) -> list[str]:
    """Splits bullet-heavy resumes into clean, meaningful candidate sentences."""
    text = clean_text_for_nlp(resume_text)
    raw_lines = [line.strip(" -•*|\t") for line in text.splitlines() if line.strip()]

    candidates = []
    seen = set()

    for line in raw_lines:
        # Further split long multi-sentence paragraphs
        parts = re.split(r"(?<=[.!?])\s+", line) if len(line) > 200 else [line]
        for part in parts:
            s = re.sub(r"\s+", " ", part).strip(" -•*|\t")
            word_count = len(s.split())

            # Skip short section headers ("EXPERIENCE", "CORE SKILLS")
            if word_count < 6 or len(s) < 35:
                continue
            # Skip contact/link header lines
            if re.search(r"@|linkedin\.com|github\.com|https?://", s, re.IGNORECASE):
                continue
            # Skip pure comma-separated keyword dumps (e.g., long Skills lists)
            if s.count(",") >= 6 and word_count <= s.count(",") * 2.5:
                continue

            norm_key = s.lower()
            if norm_key not in seen:
                seen.add(norm_key)
                candidates.append(s)

    return candidates


def generate_executive_summary(resume_text: str, top_n: int = 3) -> str:
    """
    Classical TF-IDF extractive summarizer tuned for resume layouts.
    Selects the top_n highest-scoring sentences and preserves original order.
    """
    if not resume_text or not resume_text.strip():
        return "No resume text available to summarize."

    sentences = _split_resume_sentences(resume_text)
    if not sentences:
        # Fallback to first 300 characters if text has no sentence structure
        fallback = re.sub(r"\s+", " ", clean_text_for_nlp(resume_text)).strip()
        return fallback[:300] + ("..." if len(fallback) > 300 else "")

    if len(sentences) <= top_n:
        selected = sentences
    else:
        vectorizer = TfidfVectorizer(stop_words="english")
        try:
            tfidf_matrix = vectorizer.fit_transform(sentences)
            # Normalize by sqrt(word_count) so moderately concise, informative bullets win
            lengths = np.array([max(len(s.split()), 1) for s in sentences], dtype=float)
            scores = np.asarray(tfidf_matrix.sum(axis=1)).ravel() / np.sqrt(lengths)
            top_indices = sorted(np.argsort(scores)[::-1][:top_n].tolist())
            selected = [sentences[i] for i in top_indices]
        except ValueError:
            selected = sentences[:top_n]

    formatted = [s if s.endswith((".", "!", "?")) else f"{s}." for s in selected]
    return " ".join(formatted)


def run_match_analysis(
    resume_text: str,
    resume_skills: list[str],
    jd_text: str,
    top_n_summary: int = 3,
    semantic_weight: float = 0.7,
) -> dict:
    """
    Orchestrator returning a single standardized dictionary for app.py and chatbot.py.
    """
    # 1. Pure semantic score (encodes once)
    semantic_score = compute_ats_score(resume_text, jd_text)

    # 2. Skill gap analysis
    gap = analyze_skill_gap(resume_skills, jd_text)
    skill_pct = gap["skill_match_percentage"]

    # 3. Hybrid ATS score with safe fallback if JD has no tracked skills
    if skill_pct is not None:
        ats_score = round((semantic_weight * semantic_score) + ((1.0 - semantic_weight) * skill_pct), 2)
        weighting_note = f"{int(semantic_weight * 100)}% Semantic Similarity + {int((1 - semantic_weight) * 100)}% Skill Coverage"
    else:
        ats_score = semantic_score
        weighting_note = "100% Semantic Similarity (no tracked skills detected in JD)"

    # 4. Extractive executive summary
    summary = generate_executive_summary(resume_text, top_n=top_n_summary)

    return {
        "ats_score": ats_score,
        "matched_skills": gap["matched_skills"],
        "missing_skills": gap["missing_skills"],
        "jd_skills": gap["jd_skills"],
        "skill_match_pct": skill_pct if skill_pct is not None else 0.0,
        "summary": summary,
        "score_breakdown": {
            "semantic_score": semantic_score,
            "skill_match_score": skill_pct,
            "weighting": weighting_note,
        },
    }


# --- Quick Local End-to-End Integration Test ---
if __name__ == "__main__":
    try:
        from src.parser import parse_resume
    except ImportError:
        from parser import parse_resume

    sample_pdf = "sample_resume_data_analyst.pdf"
    sample_jd = """
    We are hiring a Data Analyst to build interactive Power BI and Tableau dashboards,
    write optimized SQL pipelines, and run Python (pandas, numpy) analyses for e-commerce KPIs.
    Required skills: SQL, Python, Power BI, Tableau, Excel, Data Visualization, AWS, Docker,
    Machine Learning, and strong Communication and Stakeholder Management.
    """

    if os.path.exists(sample_pdf):
        parsed = parse_resume(sample_pdf)
        result = run_match_analysis(
            resume_text=parsed["nlp_clean_text"],
            resume_skills=parsed["skills"],
            jd_text=sample_jd,
            top_n_summary=3,
        )
        print(f"=== Match Analysis: {sample_pdf} ===")
        print(f"ATS Score:       {result['ats_score']}%")
        print(f"Breakdown:       {result['score_breakdown']}")
        print(f"Matched Skills:  {result['matched_skills']}")
        print(f"Missing Skills:  {result['missing_skills']}")
        print(f"Summary:\n  {result['summary']}")
    else:
        print(f"Place '{sample_pdf}' in the working directory to run the test.")
