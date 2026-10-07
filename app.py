from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from src.analytics import history_frame, summary
from src.config import APP_NAME, CATEGORY_INFO, NOTEBOOK_DATA, NOTEBOOK_EVALUATION, SOURCE_REPOSITORY, TAGLINE
from src.prediction import analyze_complaint, load_artifacts


st.set_page_config(page_title=APP_NAME, page_icon="◈", layout="wide", initial_sidebar_state="expanded")

PALETTE = {
    "navy": "#10233f", "navy2": "#18365e", "teal": "#0f9f91", "mint": "#c8f6e8",
    "ink": "#14243a", "muted": "#63738a", "line": "#e4ebf2", "surface": "#ffffff",
    "canvas": "#f3f7fb", "amber": "#e3a43b", "red": "#cc5261",
}

st.markdown(f"""
<style>
    :root {{ --navy:{PALETTE['navy']}; --teal:{PALETTE['teal']}; --ink:{PALETTE['ink']};
            --muted:{PALETTE['muted']}; --line:{PALETTE['line']}; --surface:{PALETTE['surface']}; }}
    .stApp {{ background:linear-gradient(180deg,#f7f9fc 0%,#eff4f8 100%); color:var(--ink); }}
    [data-testid="stHeader"] {{ background:rgba(247,249,252,.88); }}
    [data-testid="stSidebar"] {{ background:linear-gradient(175deg,#10233f 0%,#142e50 72%,#0c746e 150%); }}
    [data-testid="stSidebar"] * {{ color:#edf5fb !important; }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label {{ padding:7px 10px; border-radius:10px; }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{ background:#ffffff18; }}
    [data-testid="stAppDeployButton"], #MainMenu {{ display:none !important; }}
    .block-container {{ max-width:1380px; padding-top:2rem; padding-bottom:3rem; }}
    h1,h2,h3 {{ color:var(--ink); letter-spacing:-.025em; }}
    h1 {{ font-size:2.15rem !important; font-weight:750 !important; }}
    h2 {{ font-size:1.35rem !important; font-weight:700 !important; }}
    .brand-chip {{ display:inline-flex; align-items:center; gap:8px; border:1px solid #dbe7ed;
      background:#fff; border-radius:99px; padding:6px 12px; color:#187b75; font-size:.75rem;
      letter-spacing:.08em; font-weight:800; text-transform:uppercase; }}
    .hero {{ background:radial-gradient(circle at 86% 5%,#2c6687 0%,transparent 35%),linear-gradient(120deg,#10233f,#18365e);
      border-radius:22px; padding:30px 34px; color:white; margin:8px 0 22px; box-shadow:0 14px 35px #163b5b20; }}
    .hero h1,.hero h2,.hero p {{ color:white !important; }}
    .hero .eyebrow {{ color:#8fe0d3; font-weight:800; letter-spacing:.12em; font-size:.75rem; text-transform:uppercase; }}
    .hero .subtitle {{ color:#d7e4ef; font-size:1.03rem; margin:.35rem 0 0; }}
    .card {{ background:var(--surface); border:1px solid var(--line); border-radius:17px; padding:18px 20px;
      box-shadow:0 5px 18px #203b5510; min-height:112px; }}
    .card-label {{ color:var(--muted); font-size:.76rem; font-weight:750; letter-spacing:.08em; text-transform:uppercase; }}
    .card-value {{ color:var(--ink); font-size:1.55rem; font-weight:780; margin-top:8px; line-height:1.15; }}
    .card-note {{ color:var(--muted); font-size:.8rem; margin-top:6px; }}
    .section-kicker {{ color:#13877f; text-transform:uppercase; font-weight:800; font-size:.74rem; letter-spacing:.11em; }}
    .soft-panel {{ border:1px solid var(--line); border-radius:16px; background:#fff; padding:18px 20px; }}
    .preprocessed-text {{ color:#253c58; font-family:ui-monospace,Consolas,monospace; font-size:.86rem; line-height:1.65; overflow-wrap:anywhere; }}
    .route-box {{ background:#e8f7f3; border:1px solid #c9ede3; color:#145c56; padding:13px 16px; border-radius:12px; }}
    .risk-high {{ color:#aa3445; background:#fff0f1; border:1px solid #f6d2d7; }}
    .risk-medium {{ color:#855913; background:#fff7e8; border:1px solid #f2e0b8; }}
    .risk-low {{ color:#216c57; background:#edf9f4; border:1px solid #ccecdf; }}
    .flow {{ color:#62738a; font-size:.91rem; text-align:center; background:#fff; border:1px solid var(--line);
      border-radius:14px; padding:15px 10px; height:100%; }}
    .flow strong {{ display:block; color:var(--ink); font-size:.88rem; margin-bottom:4px; }}
    .small-note {{ color:var(--muted); font-size:.82rem; }}
    div[data-testid="stMetric"] {{ background:white; border:1px solid var(--line); padding:15px 18px; border-radius:15px; }}
    div[data-testid="stMetricLabel"] p {{ color:var(--muted); font-weight:700; }}
    .stButton>button[kind="primary"] {{ background:#0f9f91; border:0; border-radius:11px; font-weight:750; }}
    .stButton>button {{ border-radius:10px; }}
    [data-testid="stDataFrame"] {{ border:1px solid var(--line); border-radius:12px; overflow:hidden; }}
    footer {{ visibility:hidden; }}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the trained classifier…")
def get_model():
    return load_artifacts()


@st.cache_resource(show_spinner="Preparing the local NLP resources…")
def initialize_nlp():
    from src.preprocessing import ensure_nltk_resources
    ensure_nltk_resources()
    return True


def card(label: str, value: str, note: str, icon: str = "") -> None:
    st.markdown(
        f'<div class="card"><div class="card-label">{icon} {label}</div>'
        f'<div class="card-value">{value}</div><div class="card-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def hero(title: str, description: str, eyebrow: str = "Financial Complaint Intelligence") -> None:
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{eyebrow} &nbsp; · &nbsp; NLP / AI</div>'
        f'<h1>{title}</h1><p class="subtitle">{description}</p></div>',
        unsafe_allow_html=True,
    )


def render_probabilities(result: dict) -> None:
    st.markdown("#### Category probabilities")
    st.caption("Model probabilities from the saved Logistic Regression pipeline.")
    for row in result["probabilities"]:
        st.progress(row["probability"], text=f"{row['category']}  ·  {row['probability']:.1%}")


def render_analysis(result: dict) -> None:
    category = result["category"]
    priority = result["priority"]
    sentiment = result["sentiment"]
    info = CATEGORY_INFO[category]
    risk_class = f"risk-{priority['level'].lower()}"

    st.markdown('<div class="section-kicker">Analysis result</div>', unsafe_allow_html=True)
    cols = st.columns(5)
    values = [
        ("Predicted category", category, "Five-class financial classifier"),
        ("Model confidence", f"{result['confidence']:.1%}", "Maximum class probability"),
        ("Priority · rules", priority["level"].upper(), "Transparent keyword heuristic"),
        ("Sentiment · VADER", sentiment["label"], f"Compound score {sentiment['compound']:+.2f}"),
        ("Suggested team", info["department"], "Category-to-team routing rule"),
    ]
    for col, (label, value, note) in zip(cols, values):
        with col:
            card(label, value, note)

    st.markdown("")
    left, right = st.columns([1.05, .95], gap="large")
    with left:
        st.markdown("### Why this prediction?")
        exp = result["explanation"]
        st.markdown(
            f'<div class="route-box"><b>{category}</b> leads <b>{exp["runner_up"]}</b> '
            f'by a linear decision-score gap of {exp["decision_gap"]:.2f}. '
            'Terms below are TF‑IDF-weighted coefficient contributions, not SHAP values.</div>',
            unsafe_allow_html=True,
        )
        if exp["supporting_terms"]:
            st.markdown("**Terms supporting the predicted category**")
            st.dataframe(pd.DataFrame(exp["supporting_terms"], columns=["Term / n-gram", "Score contribution"]), hide_index=True, width="stretch")
        else:
            st.info("The complaint has no in-vocabulary TF-IDF terms for a term-level explanation.")
        if exp["opposing_terms"]:
            st.markdown("**Terms favoring the runner-up**")
            st.dataframe(pd.DataFrame(exp["opposing_terms"], columns=["Term / n-gram", "Score contribution"]), hide_index=True, width="stretch")
    with right:
        render_probabilities(result)
        st.markdown("#### Routing rationale")
        st.markdown(
            f'<div class="route-box">{info["icon"]} &nbsp; {info["description"]}<br><br>'
            f'<b>Suggested team:</b> {info["department"]}</div>', unsafe_allow_html=True,
        )
        st.caption("Routing is a documented category mapping for this academic prototype; no ticket is sent.")
        st.markdown("#### Priority evidence")
        if priority["matched_terms"]:
            st.write("Matched: " + " · ".join(f"`{term}`" for term in priority["matched_terms"]))
        else:
            st.write("No configured urgency or loss phrases matched.")
        st.caption(priority["method"])


def render_overview(pipeline, label_encoder) -> None:
    hero("Financial Complaint Intelligence", TAGLINE)
    st.write(
        "An academic NLP prototype that classifies financial complaints and surfaces linguistic signals "
        "to help a reviewer understand and route a case."
    )
    model = pipeline.named_steps["classifier"]
    vectorizer = pipeline.named_steps["tfidf"]
    cols = st.columns(4, gap="medium")
    with cols[0]: card("Complaint classes", str(len(label_encoder.classes_)), "Categories learned by the saved model", "◎")
    with cols[1]: card("TF-IDF vocabulary", f"{len(vectorizer.vocabulary_):,}", "Unigrams and bigrams in the fitted vectorizer", "⌕")
    with cols[2]: card("Classifier", "Logistic Regression", "Multiclass; probability output enabled", "◈")
    with cols[3]: card("Notebook accuracy", f"{NOTEBOOK_EVALUATION['accuracy']:.0%}", "Reported on 7,904 held-out rows; not recomputed here", "↗")

    st.markdown("## From complaint to next step")
    flow = st.columns(6, gap="small")
    steps = [
        ("01 · Complaint", "Natural-language narrative"), ("02 · Normalize", "Redactions, punctuation, stopwords"),
        ("03 · NLP", "Tokens, lemmas, POS, n-grams"), ("04 · TF-IDF", "Fitted 1–2 gram features"),
        ("05 · Classify", "Saved Logistic Regression model"), ("06 · Intelligence", "Evidence, priority, routing"),
    ]
    for col, (name, detail) in zip(flow, steps):
        with col:
            st.markdown(f'<div class="flow"><strong>{name}</strong>{detail}</div>', unsafe_allow_html=True)

    st.markdown("## Five supported complaint areas")
    cols = st.columns(5)
    for col, (name, info) in zip(cols, CATEGORY_INFO.items()):
        with col:
            card(info["department"], name, info["description"], info["icon"])

    st.markdown("## Current session")
    history = st.session_state.analysis_history
    stats = summary(history)
    if stats["count"]:
        a, b, c = st.columns(3)
        a.metric("Complaints analyzed", stats["count"])
        b.metric("Categories seen", stats["categories"])
        c.metric("Mean confidence", f"{stats['mean_confidence']:.1%}")
        st.caption("Session-only counts from complaints submitted in this browser session. Complaint text is not retained in analytics.")
    else:
        st.info("Analyze a complaint to begin a private, session-only activity summary.")
    st.markdown(
        f'<div class="small-note">Base model and project structure adapted from '
        f'<a href="{SOURCE_REPOSITORY}" target="_blank">Siya Tambe’s customer-complaint-NLP-classifier</a>. '
        'See About for provenance and limits.</div>', unsafe_allow_html=True,
    )


def render_analyzer(pipeline, label_encoder) -> None:
    hero("Complaint analyzer", "Classify a financial complaint, inspect its language, and review a transparent routing suggestion.", "Workspace / Analyzer")
    with st.form("complaint_form", clear_on_submit=False):
        complaint = st.text_area(
            "Describe the complaint",
            placeholder="My account was charged twice for the same transaction and the refund has not been processed.",
            height=150,
            help="Use a few sentences. Avoid entering account numbers or other sensitive personal information.",
        )
        submitted = st.form_submit_button("Analyze complaint  →", type="primary", width="stretch")
    if submitted:
        try:
            with st.spinner("Running preprocessing, NLP analysis, and classification…"):
                result = analyze_complaint(complaint, pipeline, label_encoder)
            st.session_state.current_analysis = result
            st.session_state.current_text = complaint
            st.session_state.analysis_history.append({
                "category": result["category"],
                "confidence": result["confidence"],
                "priority": result["priority"]["level"],
                "sentiment": result["sentiment"]["label"],
            })
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))
    result = st.session_state.get("current_analysis")
    if result:
        render_analysis(result)
    else:
        st.markdown("### What the analysis will show")
        a, b, c = st.columns(3)
        with a: card("Category + confidence", "Five-class model", "Original trained classifier with probability distribution", "◎")
        with b: card("Language signals", "Actual NLP", "Tokenization, lemmatization, POS tags, named entities, n-grams", "⌕")
        with c: card("Priority + route", "Transparent rules", "Lexicon sentiment, urgency cues, category-to-team mapping", "↗")


def render_nlp_insights() -> None:
    hero("NLP insights", "Inspect each linguistic step applied to the latest complaint.", "Workspace / Linguistic analysis")
    result = st.session_state.get("current_analysis")
    if not result:
        st.info("Submit a complaint in Complaint Analyzer to populate these real text-level insights.")
        return
    ling = result["linguistic"]
    st.markdown("#### Original complaint")
    st.markdown(f'<div class="soft-panel">{escape(st.session_state.current_text)}</div>', unsafe_allow_html=True)
    st.markdown("#### Readable normalized text")
    st.markdown(f'<div class="soft-panel preprocessed-text">{escape(ling["cleaned_text"] or "(empty after normalization)")}</div>', unsafe_allow_html=True)
    st.caption("Readable NLP view: redaction tokens are removed while ordinary words are preserved.")
    st.markdown("#### Input passed to the inherited classifier")
    st.markdown(f'<div class="soft-panel preprocessed-text">{escape(result["model_text"] or "(empty after model preprocessing)")}</div>', unsafe_allow_html=True)
    st.warning("For compatibility, classifier input retains the original notebook's preprocessing rule, which removes every ‘x’ character. This can alter words such as ‘extra’ and ‘Experian’; retraining on the source data would be needed to correct the saved model's vocabulary safely.")

    a, b, c = st.columns(3)
    with a:
        st.markdown("#### Tokenization")
        st.caption(f"{len(ling['tokens'])} alphabetic tokens")
        st.write(", ".join(ling["tokens"][:100]) + (", …" if len(ling["tokens"]) > 100 else ""))
    with b:
        st.markdown("#### Stopwords removed")
        st.caption(f"{len(ling['stopwords_removed'])} tokens")
        st.write(", ".join(f"`{token}`" for token in ling["stopwords_removed"]) or "No stopwords found.")
    with c:
        st.markdown("#### Stemming and lemmatization")
        st.caption("Porter stems · POS-aware WordNet lemmas")
        rows = list(zip(ling["filtered_tokens"][:35], ling["stems"][:35], ling["lemmas"][:35]))
        st.dataframe(pd.DataFrame(rows, columns=["Token", "Stem", "Lemma"]), hide_index=True, width="stretch")

    st.markdown("#### Part-of-speech tags")
    st.caption("NLTK averaged-perceptron tagger; coarse labels are mapped from its Penn Treebank tags.")
    if ling["pos_tags"]:
        st.dataframe(pd.DataFrame(ling["pos_tags"], columns=["Token", "POS"]), hide_index=True, width="stretch")
    st.markdown("#### N-grams from this complaint")
    ng1, ng2 = st.columns(2)
    with ng1:
        st.markdown("**Bigrams**")
        st.dataframe(pd.DataFrame(ling["bigrams"], columns=["Phrase", "Count"]), hide_index=True, width="stretch")
    with ng2:
        st.markdown("**Trigrams**")
        st.dataframe(pd.DataFrame(ling["trigrams"], columns=["Phrase", "Count"]), hide_index=True, width="stretch")
    st.markdown("#### Named entities")
    st.caption("NLTK's pretrained named-entity chunker; entity labels are indicative and may be unreliable on financial terminology.")
    if ling["entities"]:
        st.dataframe(pd.DataFrame(ling["entities"]), hide_index=True, width="stretch")
    else:
        st.info("No named entities were recognized in this complaint.")


def render_analytics() -> None:
    hero("Session analytics", "A compact view of the complaints analyzed in this browser session.", "Workspace / Analytics")
    history = st.session_state.analysis_history
    if not history:
        st.info("No session records yet. Analyze one or more complaints to build these charts.")
        st.caption("The CFPB CSV is not included in the source project, so corpus-wide statistics are not fabricated here.")
        return
    frame = history_frame(history)
    stats = summary(history)
    a, b, c, d = st.columns(4)
    a.metric("Submitted", stats["count"])
    b.metric("Predicted categories", stats["categories"])
    c.metric("Average confidence", f"{stats['mean_confidence']:.1%}")
    d.metric("High-priority flags", stats["high_priority"])

    charts = st.columns(3, gap="large")
    with charts[0]:
        st.markdown("### Predictions by category")
        counts = frame["category"].value_counts().rename_axis("Category").to_frame("Complaints")
        st.bar_chart(counts, color="#0f9f91", horizontal=True)
    with charts[1]:
        st.markdown("### Sentiment mix")
        mood = frame["sentiment"].value_counts().rename_axis("Sentiment").to_frame("Complaints")
        st.bar_chart(mood, color="#264f78", horizontal=True)
    with charts[2]:
        st.markdown("### Priority flags")
        risk = frame["priority"].value_counts().rename_axis("Priority").to_frame("Complaints")
        st.bar_chart(risk, color="#e3a43b", horizontal=True)
    st.markdown("### Confidence per analysis")
    confidence = frame[["confidence"]].copy()
    confidence.index = [f"Case {i + 1}" for i in range(len(confidence))]
    st.bar_chart(confidence, color="#0f9f91")
    st.caption("These charts summarize current-session classifications only. Original complaint text is not stored in the analytics history.")


def render_model_insights(pipeline, label_encoder) -> None:
    hero("Model insights", "Inspect the supplied model artifact, its notebook evaluation, and the limits of this build.", "Workspace / Model card")
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    a, b, c, d = st.columns(4)
    with a: card("Classifier", "Logistic Regression", "Multiclass classifier", "◈")
    with b: card("Feature method", "TF-IDF", "Unigrams + bigrams", "⌕")
    with c: card("Vocabulary", f"{len(vectorizer.vocabulary_):,}", "Fitted features", "▥")
    with d: card("Classes", str(len(label_encoder.classes_)), "Supported financial categories", "◎")
    st.markdown("### Fitted pipeline")
    pipeline_steps = st.columns(4, gap="small")
    for col, (title, detail) in zip(pipeline_steps, [
        ("Narrative", "Complaint text"), ("TF-IDF", "1–2 grams · min_df 2"),
        ("Logistic Regression", "C=5 · max_iter 1,000"), ("Output", "Five class probabilities"),
    ]):
        with col:
            st.markdown(f'<div class="flow"><strong>{title}</strong>{detail}</div>', unsafe_allow_html=True)
    st.markdown("### Evaluation recorded in the original training notebook")
    evaluation = NOTEBOOK_EVALUATION
    metrics = pd.DataFrame.from_dict(evaluation["classes"], orient="index")
    metrics.index.name = "Category"
    st.metric("Accuracy", f"{evaluation['accuracy']:.1%}", help=f"Notebook-reported result on {evaluation['test_rows']:,} held-out complaints")
    st.bar_chart(metrics[["precision", "recall", "f1"]], color=["#1c527d", "#0f9f91", "#8e79c8"], stack=False)
    st.dataframe(metrics.style.format({"precision": "{:.0%}", "recall": "{:.0%}", "f1": "{:.0%}"}), width="stretch")
    st.warning(
        f"Provenance: these values are present in the source notebook output. Its CFPB CSV is absent from this checkout, "
        f"so the {evaluation['test_rows']:,}-row evaluation could not be independently recomputed. "
        "Treat the figures as reported results, not a fresh validation."
    )

    st.markdown("### Most influential fitted terms")
    names = vectorizer.get_feature_names_out()
    top_rows = []
    for index, category in enumerate(label_encoder.classes_):
        top = classifier.coef_[index].argsort()[-6:][::-1]
        top_rows.extend({"Category": category, "Feature": names[i], "Coefficient": float(classifier.coef_[index, i])} for i in top)
    st.dataframe(pd.DataFrame(top_rows), hide_index=True, width="stretch")

    with st.expander("Dataset snapshot recorded in notebook"):
        st.write({
            "Loaded rows": f"{NOTEBOOK_DATA['raw_rows_loaded']:,}",
            "Balanced sample before short-text filter": f"{NOTEBOOK_DATA['balanced_rows']:,}",
            "Rows after filter": f"{NOTEBOOK_DATA['rows_after_short_text_filter']:,}",
            "Train / test split": f"{NOTEBOOK_DATA['train_rows']:,} / {NOTEBOOK_DATA['test_rows']:,}",
            "Available fields in notebook sample": "narrative, product_5, Product, Date received, Sub-product, Issue, Sub-issue, Company, State, Timely response? (plus an index column)",
            "Dataset availability": "CSV not included; original notebook loads complaints.csv from Google Drive.",
        })
    st.markdown("### What this model does not claim")
    st.write("The saved classifier predicts one of five financial categories. It does not learn sentiment, priority, named entities, or routing. Those additions are separate lexicon-based or rule-based analyses described in this app.")


def render_about() -> None:
    hero("About this implementation", "A transparent academic extension of an existing CFPB complaint-classification project.", "Project / Provenance")
    st.markdown("### Project")
    st.write("**Financial Complaint Intelligence** is an NLP-powered financial complaint analysis and smart-routing prototype. It combines an existing trained classifier with visible text-processing steps and clearly labeled heuristics.")
    st.markdown("### Academic NLP concepts demonstrated")
    st.write("Regex-based normalization, tokenization, stopword filtering, Porter stemming, POS-aware lemmatization, TF-IDF unigrams/bigrams, multiclass Logistic Regression, POS tagging, n-gram analysis, lexicon sentiment, and named-entity chunking.")
    st.markdown("### Attribution and authorship")
    st.write("Developer presentation credit: **Ankur Mishra · CSE – Artificial Intelligence & Machine Learning · University of Mumbai**.")
    st.markdown(f"The base classifier, label encoder, and notebook originate from [Siya Tambe’s repository]({SOURCE_REPOSITORY}). The pretrained model is preserved; this implementation adds a new interface, analysis modules, explainability, session analytics, rule-based priority, and routing. The source checkout contains no LICENSE file, so the upstream owner and artifact provenance are explicitly credited.")
    st.markdown("### Data and limitations")
    st.write("The training notebook samples CFPB consumer complaints and balances five categories. Its CSV is not included. The model covers only bank accounts, credit cards, credit reporting, debt collection, and loans; other complaint types may be forced into an incorrect class. VADER and the priority/routing rules are heuristic aids, not trained or audited financial decision systems.")
    st.markdown("### Privacy")
    st.write("Complaint text is processed locally in this app session. Session analytics retain only category, confidence, priority, and sentiment values in memory; they do not persist complaint text or send a ticket.")
    st.markdown("### References")
    st.markdown(f"- CFPB Consumer Complaint Database: [consumerfinance.gov](https://www.consumerfinance.gov/data-research/consumer-complaints/)\n- Base source project: [{SOURCE_REPOSITORY}]({SOURCE_REPOSITORY})\n- NLTK: [nltk.org](https://www.nltk.org/)\n- Scikit-learn: [scikit-learn.org](https://scikit-learn.org/)")


try:
    initialize_nlp()
    model_pipeline, model_encoder = get_model()
except Exception as exc:
    st.error(f"The local NLP resources or model could not be loaded: {exc}")
    st.stop()

if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []

with st.sidebar:
    st.markdown("<div style='font-size:1.45rem;font-weight:850;line-height:1.15'>◈ &nbsp; FCI</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:.72rem;opacity:.78;margin:4px 0 18px'>FINANCIAL COMPLAINT INTELLIGENCE</div>", unsafe_allow_html=True)
    page = st.radio(
        "Workspace",
        ["Overview", "Complaint Analyzer", "NLP Insights", "Analytics", "Model Insights", "About"],
        label_visibility="collapsed",
        format_func=lambda name: {
            "Overview": "⌂   Overview", "Complaint Analyzer": "⌕   Complaint Analyzer",
            "NLP Insights": "≋   NLP Insights", "Analytics": "▥   Analytics",
            "Model Insights": "◈   Model Insights", "About": "ⓘ   About",
        }[name],
    )
    st.markdown("---")
    st.caption("Local prototype · CFPB categories · no data leaves this session")
    st.markdown("<div style='position:fixed;bottom:24px;font-size:.72rem;opacity:.7'>Built by Ankur Mishra</div>", unsafe_allow_html=True)

st.markdown(
    f'<div class="brand-chip">◈ &nbsp; {APP_NAME.upper()}</div>'
    '<span style="float:right;color:#62738a;font-size:.8rem;padding-top:7px">LOCAL NLP WORKSPACE &nbsp; · &nbsp; MODEL READY</span>',
    unsafe_allow_html=True,
)

if page == "Overview":
    render_overview(model_pipeline, model_encoder)
elif page == "Complaint Analyzer":
    render_analyzer(model_pipeline, model_encoder)
elif page == "NLP Insights":
    render_nlp_insights()
elif page == "Analytics":
    render_analytics()
elif page == "Model Insights":
    render_model_insights(model_pipeline, model_encoder)
else:
    render_about()

st.markdown("<div class='small-note' style='text-align:center;margin-top:36px'>Financial Complaint Intelligence · Academic prototype · Local processing</div>", unsafe_allow_html=True)
