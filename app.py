"""
Module 4B: Intelligent Resume Analyzer & ATS Job Matcher — Gradio Web Portal
Course: BAXI 3413 Natural Language Processing (UTeM)
Description:
    Multi-tab Gradio portal (Home, Resume Analyzer, ATS Job Matcher, About)
    paired with a persistent FAQ & navigation chatbot supporting automatic
    tab redirection via gr.Tabs(selected=...).
"""

import html
import inspect
import os
from typing import Any
import gradio as gr

# Support both package structure (src/*.py) and flat folder layout
try:
    from src.parser import parse_resume
    from src.matcher import generate_executive_summary, run_match_analysis
    from src.chatbot import QUICK_PROMPTS, WELCOME_MESSAGE, get_chatbot_response
except ImportError:
    from parser import parse_resume
    from matcher import generate_executive_summary, run_match_analysis
    from chatbot import QUICK_PROMPTS, WELCOME_MESSAGE, get_chatbot_response


# ---------------------------------------------------------------------------
# Sample Data for One-Click Live Demo
# ---------------------------------------------------------------------------
SAMPLE_JD = """We are hiring a Data Analyst to build interactive Power BI and Tableau dashboards,
write optimized SQL pipelines, and run Python (pandas, numpy) analyses for e-commerce KPIs.
Required skills: SQL, Python, Power BI, Tableau, Excel, Data Visualization, AWS, Docker,
Machine Learning, and strong Communication and Stakeholder Management."""


# ---------------------------------------------------------------------------
# HTML Formatting Helpers (Escaped for Safety)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
.portal-header {
    background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%);
    color: white;
    padding: 20px 24px;
    border-radius: 12px;
    margin-bottom: 12px;
}
.portal-header h1 {
    margin: 0 0 6px 0;
    font-size: 1.75rem;
    color: white !important;
}
.portal-header p {
    margin: 0;
    opacity: 0.92;
    font-size: 0.98rem;
    color: #e0e7ff !important;
}
.card-box {
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 16px;
    background: #ffffff;
    color: #111827;
    margin-bottom: 12px;
}
.card-title {
    font-weight: 700;
    font-size: 1rem;
    margin-bottom: 8px;
    color: #1e3a8a;
}
.pill {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
    margin: 3px 4px 3px 0;
}
.pill-blue { background: #dbeafe; color: #1e40af; }
.pill-green { background: #dcfce7; color: #166534; }
.pill-red { background: #fee2e2; color: #991b1b; }
.pill-gray { background: #f3f4f6; color: #374151; }
.score-bar-bg {
    width: 100%;
    height: 14px;
    background: #e5e7eb;
    border-radius: 999px;
    overflow: hidden;
    margin: 10px 0;
}
.score-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.4s ease;
}
"""


def _render_pills(items: list[str], pill_class: str, empty_text: str = "None detected") -> str:
    if not items:
        return f"<span class='pill pill-gray'>{html.escape(empty_text)}</span>"
    return "".join(
        f"<span class='pill {pill_class}'>{html.escape(str(item))}</span>"
        for item in items
    )


def _render_analyzer_html(parsed: dict[str, Any], filename: str, summary: str) -> str:
    emails = ", ".join(parsed.get("emails", [])) or "Not found"
    phones = ", ".join(parsed.get("phones", [])) or "Not found"
    locations = parsed.get("locations", [])
    orgs = parsed.get("organizations", [])
    skills = parsed.get("skills", [])
    word_count = parsed.get("word_count", 0)

    return f"""
    <div class="card-box">
        <div class="card-title">Candidate Overview — {html.escape(filename)}</div>
        <p style="margin:4px 0;"><strong>Word Count:</strong> {word_count} words</p>
        <p style="margin:4px 0;"><strong>Email(s):</strong> {html.escape(emails)}</p>
        <p style="margin:4px 0;"><strong>Phone(s):</strong> {html.escape(phones)}</p>
        <p style="margin:6px 0 2px 0;"><strong>Locations (NER):</strong></p>
        <div>{_render_pills(locations, "pill-gray", "None detected")}</div>
        <p style="margin:8px 0 2px 0;"><strong>Organizations / Entities (NER):</strong></p>
        <div>{_render_pills(orgs, "pill-gray", "None detected")}</div>
    </div>

    <div class="card-box">
        <div class="card-title">Detected Skills ({len(skills)})</div>
        <div>{_render_pills(skills, "pill-blue", "No tracked skills found")}</div>
    </div>

    <div class="card-box">
        <div class="card-title">Executive Summary (TF-IDF Extractive)</div>
        <p style="margin:0; line-height:1.55;">{html.escape(summary)}</p>
    </div>
    """


def _render_match_html(result: dict[str, Any], filename: str) -> str:
    ats = float(result.get("ats_score", 0.0))
    breakdown = result.get("score_breakdown", {})
    sem = float(breakdown.get("semantic_score", 0.0))
    sk_pct = breakdown.get("skill_match_score")
    weighting = breakdown.get("weighting", "")

    matched = result.get("matched_skills", [])
    missing = result.get("missing_skills", [])
    summary = result.get("summary", "")

    if ats >= 75:
        color, verdict = "#16a34a", "Strong Match"
    elif ats >= 50:
        color, verdict = "#d97706", "Moderate Match"
    else:
        color, verdict = "#dc2626", "Low Match"

    skill_line = (
        f"{sk_pct:.2f}% ({len(matched)}/{len(matched) + len(missing)} tracked JD skills)"
        if sk_pct is not None
        else "N/A (no tracked skills found in JD)"
    )

    return f"""
    <div class="card-box">
        <div class="card-title">ATS Match Report — {html.escape(filename)}</div>
        <div style="display:flex; align-items:baseline; gap:12px;">
            <span style="font-size:2.2rem; font-weight:800; color:{color};">{ats:.2f}%</span>
            <span style="font-weight:700; color:{color};">{verdict}</span>
        </div>
        <div class="score-bar-bg">
            <div class="score-bar-fill" style="width:{min(max(ats, 0), 100):.1f}%; background:{color};"></div>
        </div>
        <p style="margin:4px 0;"><strong>Semantic Similarity (MiniLM):</strong> {sem:.2f}%</p>
        <p style="margin:4px 0;"><strong>Skill Coverage:</strong> {html.escape(skill_line)}</p>
        <p style="margin:4px 0; font-size:0.88rem; color:#4b5563;"><em>Formula: {html.escape(weighting)}</em></p>
    </div>

    <div class="card-box">
        <div class="card-title">Matched Skills ({len(matched)})</div>
        <div>{_render_pills(matched, "pill-green", "No matching skills detected")}</div>
        <div class="card-title" style="margin-top:14px;">Missing Skills ({len(missing)})</div>
        <div>{_render_pills(missing, "pill-red", "None — all tracked JD skills covered!")}</div>
    </div>

    <div class="card-box">
        <div class="card-title">Candidate Executive Summary</div>
        <p style="margin:0; line-height:1.55;">{html.escape(summary)}</p>
    </div>
    """


def _extract_filepath(file_obj: Any) -> str | None:
    if file_obj is None:
        return None
    if isinstance(file_obj, str):
        return file_obj
    if hasattr(file_obj, "name"):
        return file_obj.name
    return None


# ---------------------------------------------------------------------------
# Event Handlers
# ---------------------------------------------------------------------------
def handle_analyze_resume(file_obj: Any, top_n_summary: int):
    """Parses uploaded resume, runs standalone TF-IDF summary, and updates session state."""
    file_path = _extract_filepath(file_obj)
    if not file_path:
        msg = "<div class='card-box' style='border-color:#fca5a5;'>Please upload a PDF, DOCX, or TXT resume first.</div>"
        return msg, "", None, None, "No resume loaded yet. Upload one in **Resume Analyzer** or upload directly below."

    try:
        parsed = parse_resume(file_path)
        summary = generate_executive_summary(parsed["nlp_clean_text"], top_n=int(top_n_summary))
        filename = os.path.basename(file_path)
        parsed["_filename"] = filename

        report_html = _render_analyzer_html(parsed, filename, summary)
        matcher_status = (
            f"Active resume loaded from Analyzer: **`{filename}`** "
            f"({parsed['word_count']} words, {len(parsed['skills'])} skills detected). "
            "Paste a job description below or upload a different file."
        )
        return report_html, parsed["raw_text"], parsed, None, matcher_status

    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        err_html = (
            f"<div class='card-box' style='border-color:#ef4444; background:#fef2f2;'>"
            f"<strong style='color:#991b1b;'>Could not process resume:</strong> {html.escape(str(exc))}</div>"
        )
        return err_html, "", None, None, "Resume parsing failed. Please upload a valid text-based PDF, DOCX, or TXT file."
    except Exception as exc:
        err_html = (
            f"<div class='card-box' style='border-color:#ef4444; background:#fef2f2;'>"
            f"<strong style='color:#991b1b;'>Unexpected error:</strong> {html.escape(str(exc))}</div>"
        )
        return err_html, "", None, None, "An unexpected error occurred during parsing."


def handle_match_job(
    jd_text: str,
    matcher_file_obj: Any,
    parsed_state: dict[str, Any] | None,
    top_n_summary: int,
):
    """Runs hybrid ATS matching + skill gap analysis using either uploaded or active session resume."""
    if not jd_text or not jd_text.strip():
        msg = "<div class='card-box' style='border-color:#fca5a5;'>Please paste a Job Description (or click <strong>Load Sample JD</strong>) before running ATS Match.</div>"
        return msg, parsed_state, None, gr.update()

    active_parsed = parsed_state
    status_update = gr.update()

    # If the user uploaded a resume directly inside the Matcher tab, parse it first
    direct_path = _extract_filepath(matcher_file_obj)
    if direct_path:
        try:
            active_parsed = parse_resume(direct_path)
            filename = os.path.basename(direct_path)
            active_parsed["_filename"] = filename
            status_update = (
                f"Active resume loaded: **`{filename}`** "
                f"({active_parsed['word_count']} words, {len(active_parsed['skills'])} skills detected)."
            )
        except Exception as exc:
            err_html = (
                f"<div class='card-box' style='border-color:#ef4444; background:#fef2f2;'>"
                f"<strong style='color:#991b1b;'>Could not parse resume:</strong> {html.escape(str(exc))}</div>"
            )
            return err_html, parsed_state, None, status_update

    if not active_parsed:
        msg = (
            "<div class='card-box' style='border-color:#fca5a5;'>"
            "No resume loaded yet. Please upload a resume in the <strong>Resume Analyzer</strong> tab "
            "or attach one using the upload box on this tab.</div>"
        )
        return msg, parsed_state, None, status_update

    try:
        result = run_match_analysis(
            resume_text=active_parsed["nlp_clean_text"],
            resume_skills=active_parsed["skills"],
            jd_text=jd_text,
            top_n_summary=int(top_n_summary),
        )
        filename = active_parsed.get("_filename", "Uploaded Resume")
        match_html = _render_match_html(result, filename)
        return match_html, active_parsed, result, status_update

    except Exception as exc:
        err_html = (
            f"<div class='card-box' style='border-color:#ef4444; background:#fef2f2;'>"
            f"<strong style='color:#991b1b;'>Matching error:</strong> {html.escape(str(exc))}</div>"
        )
        return err_html, active_parsed, None, status_update


def handle_chat(
    user_message: str,
    history: list[dict[str, Any]] | None,
    parsed_state: dict[str, Any] | None,
    match_state: dict[str, Any] | None,
):
    """Processes chatbot input, updates history, and optionally redirects the active tab."""
    chat_history = list(history or [])
    if not user_message or not user_message.strip():
        return "", chat_history, gr.update()

    reply, target_tab = get_chatbot_response(user_message, parsed_state, match_state)
    chat_history.append({"role": "user", "content": user_message})
    chat_history.append({"role": "assistant", "content": reply})

    tab_update = gr.Tabs(selected=target_tab) if target_tab else gr.update()
    return "", chat_history, tab_update


def handle_clear_chat():
    return [{"role": "assistant", "content": WELCOME_MESSAGE}]


# ---------------------------------------------------------------------------
# Build Gradio Application (Compatible with Gradio 5.x and 6.x)
# ---------------------------------------------------------------------------
def build_app() -> tuple[gr.Blocks, dict[str, Any]]:
    theme = gr.themes.Soft(primary_hue="blue", secondary_hue="slate")
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    launch_params = inspect.signature(gr.Blocks.launch).parameters

    blocks_kwargs: dict[str, Any] = {"title": "Intelligent Resume Analyzer & ATS Matcher"}
    launch_kwargs: dict[str, Any] = {}

    if "theme" in launch_params:
        # Gradio 6.x passes theme & css to launch()
        launch_kwargs["theme"] = theme
        launch_kwargs["css"] = CUSTOM_CSS
    else:
        # Gradio 4.x / 5.x passes theme & css to Blocks()
        if "theme" in blocks_params:
            blocks_kwargs["theme"] = theme
        if "css" in blocks_params:
            blocks_kwargs["css"] = CUSTOM_CSS

    chatbot_kwargs: dict[str, Any] = {"label": "Portal Assistant", "height": 460}
    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
        chatbot_kwargs["type"] = "messages"

    with gr.Blocks(**blocks_kwargs) as demo:
        # Shared per-user session state
        parsed_state = gr.State(value=None)
        match_state = gr.State(value=None)

        # Header Banner
        gr.HTML(
            """
            <div class="portal-header">
                <h1>Intelligent Resume Analyzer &amp; ATS Job Matcher</h1>
                <p>BAXI 3413 Natural Language Processing Portal — Automated Resume Parsing, Semantic ATS Scoring, Skill Gap Analysis &amp; Extractive Summarization</p>
            </div>
            """
        )

        with gr.Row():
            # Left / Main Workspace (Tabs)
            with gr.Column(scale=7):
                with gr.Tabs(selected="home") as main_tabs:

                    # -------------------- TAB 1: HOME --------------------
                    with gr.TabItem("Home", id="home"):
                        gr.Markdown(
                            """
                            ## Welcome to the Resume Analyzer & Job Matcher Portal

                            This intelligent NLP web application helps **recruiters** screen candidates faster and helps **job seekers** evaluate how closely their resume aligns with a target job description.

                            ### What You Can Do
                            1. **Resume Analyzer:** Upload a `.pdf`, `.docx`, or `.txt` resume to automatically extract contact details, domain skills, organizations/locations (via spaCy NER), and a 3–4 sentence **TF-IDF Executive Summary**.
                            2. **ATS Job Matcher:** Paste any Job Description to get a transparent **0–100% Hybrid ATS Score** (70% `all-MiniLM-L6-v2` semantic similarity + 30% exact skill coverage) plus clear **Matched vs. Missing Skills**.
                            3. **Interactive Portal Assistant (Right Panel):** Ask questions about the project, your ATS breakdown, or tell the chatbot where to navigate—it automatically switches tabs for you.
                            """
                        )
                        with gr.Row():
                            btn_go_analyzer = gr.Button("Open Resume Analyzer", variant="primary")
                            btn_go_matcher = gr.Button("Open ATS Job Matcher", variant="secondary")
                            btn_go_about = gr.Button("Project Info & NLP Stack")

                    # ---------------- TAB 2: RESUME ANALYZER -------------
                    with gr.TabItem("Resume Analyzer", id="analyzer"):
                        gr.Markdown(
                            "Upload a text-based **PDF**, **DOCX**, or **TXT** resume to extract structured candidate entities and generate an extractive executive summary."
                        )
                        with gr.Row():
                            analyzer_file = gr.File(
                                label="Upload Resume (.pdf, .docx, .txt)",
                                file_types=[".pdf", ".docx", ".txt"],
                                type="filepath",
                            )
                            with gr.Column():
                                analyzer_top_n = gr.Slider(
                                    minimum=2,
                                    maximum=5,
                                    value=3,
                                    step=1,
                                    label="Executive Summary Sentences",
                                )
                                analyze_btn = gr.Button("Analyze Resume", variant="primary")
                                goto_matcher_btn = gr.Button("Proceed to ATS Job Matcher →")

                        analyzer_output = gr.HTML(
                            value="<div class='card-box'>Upload a resume and click <strong>Analyze Resume</strong> to view extracted entities, skills, and summary.</div>"
                        )
                        with gr.Accordion("View Extracted Raw Text", open=False):
                            raw_text_box = gr.Textbox(
                                label="Extracted Text",
                                lines=10,
                                interactive=False,
                            )

                    # ---------------- TAB 3: ATS JOB MATCHER -------------
                    with gr.TabItem("ATS Job Matcher", id="matcher"):
                        matcher_status_md = gr.Markdown(
                            "No resume loaded yet. Upload one in **Resume Analyzer** or upload directly below."
                        )
                        with gr.Row():
                            matcher_file = gr.File(
                                label="Optional: Upload / Replace Resume (.pdf, .docx, .txt)",
                                file_types=[".pdf", ".docx", ".txt"],
                                type="filepath",
                            )
                            matcher_top_n = gr.Slider(
                                minimum=2,
                                maximum=5,
                                value=3,
                                step=1,
                                label="Summary Sentences",
                            )

                        jd_input = gr.Textbox(
                            label="Target Job Description",
                            placeholder="Paste the job responsibilities and required skills here...",
                            lines=7,
                        )
                        with gr.Row():
                            match_btn = gr.Button("Run ATS Match", variant="primary")
                            sample_jd_btn = gr.Button("Load Sample JD")

                        match_output = gr.HTML(
                            value="<div class='card-box'>Paste a Job Description and click <strong>Run ATS Match</strong> to view your ATS score, breakdown, and skill gap analysis.</div>"
                        )

                    # -------------------- TAB 4: ABOUT -------------------
                    with gr.TabItem("About", id="about"):
                        gr.Markdown(
                            """
                            ## About This Project
                            **Course:** BAXI 3413 Natural Language Processing — Faculty of Artificial Intelligence and Cyber Security, Universiti Teknikal Malaysia Melaka (UTeM).

                            ### System Architecture & NLP Techniques

                            | Module | Responsibility | Core Techniques & Libraries |
                            | :--- | :--- | :--- |
                            | **1. Resume Parser (`src/parser.py`)** | Multi-format text extraction, cleaning, contact & entity extraction | PyMuPDF (`sort=True`), `python-docx` (paragraphs + tables), Regex, NLTK (stopwords, WordNet lemmatizer), spaCy (`en_core_web_sm` NER) |
                            | **2. ATS Matcher & Summarizer (`src/matcher.py`)** | 0–100% hybrid ATS match score, skill gap analysis, 3–4 sentence summary | `sentence-transformers` (`all-MiniLM-L6-v2`), Cosine Similarity, Set-based skill intersection, TF-IDF extractive summarization |
                            | **3. Portal & Assistant (`app.py`, `src/chatbot.py`)** | Multi-tab interactive web UI & context-aware FAQ assistant with tab redirection | Gradio Blocks, `gr.State`, `gr.Tabs(selected=...)`, intent-based FAQ routing |

                            ### Key Strengths
                            - **Balanced NLP Design:** Combines classical NLP (regex, lemmatization, TF-IDF extractive summarization) with neural sentence embeddings (`all-MiniLM-L6-v2`).
                            - **Transparent & Explainable:** Breaks down the ATS score into semantic similarity vs. exact skill coverage and lists every matched/missing skill.
                            - **Local & Zero API Cost:** Runs fully offline after initial model download with no external LLM fees.

                            ### Known Limitations & Future Improvements
                            - **Scanned PDFs:** Image-only resumes require OCR (e.g., `pytesseract`), which is planned as future work.
                            - **General-Purpose NER:** `en_core_web_sm` is not fine-tuned on resumes, so capitalized section headers or software tools can occasionally appear under Organizations/Locations.
                            - **Fixed Skill Dictionary:** Skill gap badges track curated cross-industry keywords; unlisted niche tools are still captured via semantic similarity.
                            """
                        )

            # Right Persistent Panel (Chatbot with Tab Redirection)
            with gr.Column(scale=3):
                gr.Markdown("### Portal Assistant")
                chatbot_ui = gr.Chatbot(
                    value=[{"role": "assistant", "content": WELCOME_MESSAGE}],
                    **chatbot_kwargs,
                )
                chat_input = gr.Textbox(
                    placeholder="Ask a question or request a tab...",
                    show_label=False,
                    lines=1,
                )
                with gr.Row():
                    send_btn = gr.Button("Send", variant="primary", scale=2)
                    clear_btn = gr.Button("Clear", scale=1)

                gr.Markdown("**Quick Questions:**")
                quick_buttons = []
                for prompt_text in QUICK_PROMPTS:
                    quick_buttons.append(gr.Button(prompt_text, size="sm"))

        # -------------------------------------------------------------------
        # Wire Event Listeners
        # -------------------------------------------------------------------
        # Home shortcut buttons
        btn_go_analyzer.click(lambda: gr.Tabs(selected="analyzer"), outputs=main_tabs)
        btn_go_matcher.click(lambda: gr.Tabs(selected="matcher"), outputs=main_tabs)
        btn_go_about.click(lambda: gr.Tabs(selected="about"), outputs=main_tabs)
        goto_matcher_btn.click(lambda: gr.Tabs(selected="matcher"), outputs=main_tabs)

        # Resume Analyzer
        analyze_btn.click(
            fn=handle_analyze_resume,
            inputs=[analyzer_file, analyzer_top_n],
            outputs=[analyzer_output, raw_text_box, parsed_state, match_state, matcher_status_md],
        )

        # ATS Job Matcher
        sample_jd_btn.click(fn=lambda: SAMPLE_JD, outputs=jd_input)
        match_btn.click(
            fn=handle_match_job,
            inputs=[jd_input, matcher_file, parsed_state, matcher_top_n],
            outputs=[match_output, parsed_state, match_state, matcher_status_md],
        )

        # Chatbot (Enter key, Send button, Clear button, and Quick Prompts)
        chat_input.submit(
            fn=handle_chat,
            inputs=[chat_input, chatbot_ui, parsed_state, match_state],
            outputs=[chat_input, chatbot_ui, main_tabs],
        )
        send_btn.click(
            fn=handle_chat,
            inputs=[chat_input, chatbot_ui, parsed_state, match_state],
            outputs=[chat_input, chatbot_ui, main_tabs],
        )
        clear_btn.click(fn=handle_clear_chat, outputs=chatbot_ui)

        for q_btn, q_text in zip(quick_buttons, QUICK_PROMPTS):
            q_btn.click(
                fn=lambda history, p_state, m_state, text=q_text: handle_chat(text, history, p_state, m_state),
                inputs=[chatbot_ui, parsed_state, match_state],
                outputs=[chat_input, chatbot_ui, main_tabs],
            )

    return demo, launch_kwargs


if __name__ == "__main__":
    app, launch_opts = build_app()
    app.launch(**launch_opts)
