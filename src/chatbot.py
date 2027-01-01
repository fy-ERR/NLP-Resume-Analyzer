"""
Module 4A: Portal FAQ & Navigation Chatbot
Course: BAXI 3413 Natural Language Processing
Description:
    Handles 10+ common project and portal queries, inspects the user's current
    resume/match session state for personalized explanations, and returns a
    target tab ID for automatic Gradio tab redirection via gr.Tabs(selected=...).
"""

import re
from typing import Any

VALID_TABS = {"home", "analyzer", "matcher", "about"}

WELCOME_MESSAGE = (
    "Hi! I'm your **Resume Analyzer Assistant**. Ask me how this portal works, "
    "what NLP techniques power it, why your ATS score looks the way it does, or "
    "tell me where you want to go (e.g., *'Where do I paste a job description?'*)."
)

QUICK_PROMPTS = [
    "Where can I upload my resume?",
    "Where do I paste a job description?",
    "How is the ATS score calculated?",
    "What skills am I missing?",
    "What NLP techniques are used?",
    "What file formats are supported?",
]


def _score_patterns(text: str, patterns: list[str]) -> int:
    """Counts keyword/regex hits in a normalized lowercase user message."""
    score = 0
    for pat in patterns:
        if re.search(pat, text):
            score += 1
    return score


def _format_live_results(
    parsed_state: dict[str, Any] | None,
    match_state: dict[str, Any] | None,
) -> tuple[str, str | None]:
    """Generates a dynamic explanation from the user's latest analysis session."""
    if match_state:
        score = match_state.get("ats_score", 0.0)
        breakdown = match_state.get("score_breakdown", {})
        sem = breakdown.get("semantic_score", 0.0)
        sk_pct = breakdown.get("skill_match_score")
        matched = match_state.get("matched_skills", [])
        missing = match_state.get("missing_skills", [])

        lines = [
            f"Your latest **ATS Match Score is {score:.2f}%**.",
            f"- **Semantic Similarity (MiniLM):** {sem:.2f}%",
        ]
        if sk_pct is not None:
            lines.append(f"- **Skill Coverage:** {sk_pct:.2f}% ({breakdown.get('weighting', '70/30 blend')})")
        else:
            lines.append("- **Skill Coverage:** No tracked keywords were detected in the JD, so the score used 100% semantic similarity.")

        lines.append(
            f"- **Matched Skills ({len(matched)}):** {', '.join(matched) if matched else 'None detected'}"
        )
        if missing:
            lines.append(
                f"- **Missing Skills ({len(missing)}):** {', '.join(missing)}"
            )
            lines.append(
                "\n**Tip:** If you have hands-on experience with any missing skills above, "
                "add them clearly in your Skills or Experience bullets to lift your score."
            )
        else:
            lines.append("- **Missing Skills:** None—your resume covers all tracked skills from this job description!")

        return "\n".join(lines), "matcher"

    if parsed_state:
        skills = parsed_state.get("skills", [])
        return (
            f"Your resume is already parsed (**{parsed_state.get('word_count', 0)} words**, "
            f"**{len(skills)} skills** detected: {', '.join(skills[:10]) or 'None'}), "
            "but you haven't matched it against a job description yet.\n\n"
            "I've opened the **ATS Job Matcher** tab—paste a job description there and click **Run ATS Match**!",
            "matcher",
        )

    return (
        "You haven't uploaded a resume or run a job match yet. "
        "I'm redirecting you to the **Resume Analyzer** tab so you can upload a PDF, DOCX, or TXT file first!",
        "analyzer",
    )


def get_chatbot_response(
    user_message: str,
    parsed_state: dict[str, Any] | None = None,
    match_state: dict[str, Any] | None = None,
) -> tuple[str, str | None]:
    """
    Processes a user message and returns:
        (reply_markdown: str, target_tab_id: str | None)

    target_tab_id is one of {'home', 'analyzer', 'matcher', 'about'} or None
    when no tab switch is needed.
    """
    if not user_message or not user_message.strip():
        return "Please type a question or click one of the quick prompts below.", None

    msg = user_message.strip().lower()

    # 1. Context-aware queries about the user's own score / missing skills
    if re.search(
        r"\b(my score|why is my|missing skill|skill gap|improve my|my match|my result|what skills am i missing)\b",
        msg,
    ):
        return _format_live_results(parsed_state, match_state)

    # 2. Intent routing rules: (intent_name, regex_patterns, reply, target_tab)
    intents: list[tuple[str, list[str], str, str | None]] = [
        (
            "go_matcher",
            [
                r"\b(job description|paste.*jd|\bjd\b|match tab|matcher|compare|check my ats|match my resume)\b",
                r"\b(go to|open|take me|redirect|where).*(match|ats|job)\b",
            ],
            "I've switched you to the **ATS Job Matcher** tab. Paste any target job description there "
            "(your analyzed resume carries over automatically, or you can upload a file directly) and click **Run ATS Match**.",
            "matcher",
        ),
        (
            "go_analyzer",
            [
                r"\b(upload|parse|analyze|analyse|extract|start|get started|scan my resume)\b",
                r"\b(go to|open|take me|redirect|where).*(analyz|upload|resume)\b",
            ],
            "I've opened the **Resume Analyzer** tab for you. Upload a `.pdf`, `.docx`, or `.txt` resume "
            "and click **Analyze Resume** to extract contacts, skills, entities, and an executive summary.",
            "analyzer",
        ),
        (
            "formats",
            [
                r"\b(format|file type|pdf|docx|word|txt|scanned|image pdf|ocr|error|supported file)\b",
            ],
            "**Supported formats:** `.pdf` (text-based), `.docx` (including layout tables), and `.txt`.\n\n"
            "**Limitations:** Image-only / scanned PDFs cannot be read yet because OCR is not integrated—if you see an empty-text error, "
            "export the resume as a text-based PDF or DOCX. I've opened the **Resume Analyzer** tab if you'd like to try uploading one.",
            "analyzer",
        ),
        (
            "ats_formula",
            [
                r"\b(ats|score|calculat|formula|how.*match|weight|70|30|cosine|semantic|minilm)\b",
            ],
            "The **ATS Match Score (0–100%)** uses a transparent hybrid formula:\n"
            "- **70% Semantic Similarity:** Encodes both your resume and the job description with `all-MiniLM-L6-v2` sentence embeddings and computes cosine similarity.\n"
            "- **30% Skill Coverage:** Computes the exact intersection between your extracted resume skills and skills required in the job description.\n\n"
            "If a job description contains no tracked keywords, the scorer safely falls back to **100% Semantic Similarity**.",
            None,
        ),
        (
            "summary_info",
            [
                r"\b(summar|executive|extractive|tf-?idf|bullet|how.*summary)\b",
            ],
            "The **Executive Summary** uses classical **TF-IDF extractive summarization**:\n"
            "1. Splits the resume cleanly by line/bullet while filtering out short section headers, contact links, and raw skill dumps.\n"
            "2. Scores each candidate sentence by length-normalized TF-IDF weight.\n"
            "3. Picks the top 3–4 highest-value highlights and re-sorts them in their original reading order—fast, deterministic, and zero API cost.",
            None,
        ),
        (
            "tech_stack",
            [
                r"\b(technique|nlp|library|libraries|model|spacy|nltk|pymupdf|architecture|how.*built|tech stack)\b",
            ],
            "This portal combines classical and modern NLP techniques across three core modules:\n"
            "- **Parser (`parser.py`):** PyMuPDF (`sort=True`), `python-docx`, Regex, NLTK stopwords & WordNet lemmatizer, and spaCy (`en_core_web_sm`) NER.\n"
            "- **Matcher & Summarizer (`matcher.py`):** `sentence-transformers` (`all-MiniLM-L6-v2`) cosine similarity, set-based skill-gap intersection, and TF-IDF extractive summarization.\n"
            "- **Portal & Chatbot (`app.py`, `chatbot.py`):** Multi-tab Gradio interface with session state and tab redirection.\n\n"
            "I've switched you to the **About** tab to view the full architecture table.",
            "about",
        ),
        (
            "privacy",
            [
                r"\b(privacy|private|store|save|data|offline|api|safe|security|openai|cost|free)\b",
            ],
            "All resume parsing, embeddings, and summarization run **100% locally on your machine**—no resume data is sent to paid external LLM APIs, "
            "and uploaded files are only kept in memory for your current Gradio session (internet is only needed once to download the open-source NLP models).",
            None,
        ),
        (
            "go_about",
            [
                r"\b(about|project info|course|baxi|utem|team|who made|author|limitation|strength|weakness)\b",
            ],
            "This system was built for **BAXI 3413 Natural Language Processing (UTeM)** to help recruiters screen candidates faster "
            "and help job seekers spot skill gaps before applying. I've opened the **About** tab with full project details and limitations.",
            "about",
        ),
        (
            "go_home",
            [
                r"\b(home|main page|overview|welcome|dashboard|start page)\b",
            ],
            "I've brought you back to the **Home** tab for an overview of the portal workflow.",
            "home",
        ),
        (
            "help",
            [
                r"\b(hi|hello|hey|help|what can you do|menu|guide|how to use|features)\b",
            ],
            "Here is what I can help you with:\n"
            "1. **Navigate the portal:** Ask to open the *Resume Analyzer*, *ATS Job Matcher*, *Home*, or *About* tab.\n"
            "2. **Explain your results:** Ask *'Why is my score X%?'* or *'What skills am I missing?'* after running a match.\n"
            "3. **Explain the NLP pipeline:** Ask about *ATS scoring*, *executive summarization*, *supported file formats*, *privacy*, or the *NLP tech stack*.",
            None,
        ),
    ]

    best_reply = None
    best_tab = None
    best_score = 0

    for _, patterns, reply, tab in intents:
        s = _score_patterns(msg, patterns)
        if s > best_score:
            best_score = s
            best_reply = reply
            best_tab = tab

    if best_score > 0 and best_reply is not None:
        return best_reply, best_tab

    # Fallback response guiding the user to supported queries
    return (
        "I didn't quite catch that, but I can answer questions about:\n"
        "- **Uploading resumes & supported formats** (PDF, DOCX, TXT)\n"
        "- **ATS score calculation** and **your missing skills**\n"
        "- **Executive summarization** and **NLP techniques used**\n"
        "- **Navigating** to the *Resume Analyzer*, *ATS Job Matcher*, or *About* tabs\n\n"
        "Try clicking one of the quick questions below!",
        None,
    )
