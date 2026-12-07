# Financial Complaint Intelligence

### NLP-Powered Financial Complaint Analysis & Smart Routing

**Turn customer complaints into actionable intelligence.**

Financial Complaint Intelligence (FCI) is a local academic prototype for analyzing financial complaint narratives. It combines an existing five-class TF-IDF + Logistic Regression model with visible NLP steps, linear-model evidence, lexicon sentiment, transparent priority rules, and suggested team routing.

> This is an educational decision-support prototype. It does not open cases, contact institutions, or make financial decisions.

## Screenshots

Captured from the running local application using synthetic complaints. No screenshots are mockups.

| Overview | Complaint analysis |
|---|---|
| ![FCI overview](screenshots/01-dashboard.png) | ![Complaint analysis](screenshots/02-complaint-analyzer.png) |

| NLP insights | Session analytics |
|---|---|
| ![NLP insights](screenshots/03-nlp-insights.png) | ![Session analytics](screenshots/04-analytics.png) |

| Model insights | |
|---|---|
| ![Model insights](screenshots/05-model-insights.png) | |

## Problem statement

Financial service teams receive unstructured complaints that need to be understood and directed to the right group. Manually sorting narratives is slow and can obscure recurring topics. This project demonstrates how classical NLP and machine learning can classify complaint text and expose useful linguistic evidence to a human reviewer.

## Motivation

The project turns the supplied classifier into a study tool: a reviewer can see how text is normalized, what words influenced a linear prediction, and which separate heuristics suggested sentiment, priority, and a team. It keeps the inherited model and its limitations visible instead of presenting derived signals as trained predictions.

## Objectives

- Classify complaint text into the five categories supported by the supplied model.
- Make preprocessing and NLP operations visible for study.
- Explain a linear model decision using feature contributions, without claiming SHAP or LIME.
- Add a clearly labeled lexicon-based sentiment signal and rule-based priority/routing suggestions.
- Keep analysis local and show session analytics without retaining complaint text.

## Features

- **Complaint analysis:** category, probability distribution, confidence, and TF-IDF / coefficient evidence.
- **NLP insights:** regex normalization, tokenization, removed stopwords, Porter stems, POS-aware WordNet lemmas, POS tags, bigrams, trigrams, and NLTK named-entity chunks.
- **Sentiment:** VADER lexicon polarity and component scores. This is not trained on CFPB labels and can misread financial complaint context.
- **Priority:** explicit keyword rules for urgency, fraud, account access, and loss cues. The result is a rule-based heuristic, not an ML prediction.
- **Smart routing:** transparent category-to-team mapping for the five model classes. It only suggests a team; it does not route or submit a ticket.
- **Explainability:** positive and opposing term contributions to the saved Logistic Regression decision score versus the runner-up class.
- **Session analytics:** category, confidence, priority, and sentiment counts from the current browser session. Raw complaint text is not stored in the analytics history.
- **Model insights:** fitted model details, top class coefficients, and the evaluation values recorded in the source notebook, clearly labeled as not independently reproduced.

## Technologies used

| Technology | Role |
|---|---|
| Python | Application and analysis code |
| Streamlit | Local multi-section interface |
| scikit-learn | Saved TF-IDF + Logistic Regression classifier and probabilities |
| NLTK | Tokenization, stopwords, stemming, WordNet, POS, NER, and VADER lexicon |
| pandas / NumPy | Session summaries and model outputs |

No transformer or external hosted AI API is used.

## NLP and classification pipeline

```text
Complaint text
  → redaction-aware NLP view and legacy model-compatible normalization
  → tokenization / stopword filtering / POS-aware lemmatization / stemming
  → TF-IDF features (unigrams + bigrams)
  → saved Logistic Regression classifier
  → class probabilities + coefficient evidence
  → VADER sentiment + transparent priority and routing rules
```

The classifier input intentionally reproduces the source notebook's preprocessing, including its broad removal of the letter `x`. This keeps the saved model aligned with its training vocabulary, but it can change terms such as `extra` and `Experian`. The NLP-insights view shows a corrected redaction-aware normalization separately. The pretrained model was not retrained because the training CSV is not in the source repository.

## System architecture

```text
app.py
 ├─ src/prediction.py       saved model, probabilities, coefficient evidence
 ├─ src/preprocessing.py    tokenization, morphology, POS, NER, n-grams
 ├─ src/intelligence.py     VADER sentiment and rule-based priority
 ├─ src/analytics.py        in-memory session summaries
 └─ src/config.py           category, routing, and notebook evaluation metadata
```

The saved pipeline contains both the fitted `TfidfVectorizer` and `LogisticRegression` estimator. The `LabelEncoder` maps numeric outputs to category names.

## Model and dataset

| Item | Detail |
|---|---|
| Classifier | Logistic Regression, `C=5`, `max_iter=1000` |
| Features | TF-IDF, 1–2 grams, `min_df=2`, up to 50,000 features, sublinear term frequency |
| Classes | Bank Accounts and Services; Credit Card Services; Credit Reporting; Debt Collection; Loans |
| Dataset source | CFPB Consumer Complaint Database, referenced through the original notebook |
| Notebook sample | 150,000 rows loaded; 40,000 balanced; 39,519 after the short-text filter |
| Train / test | 31,615 / 7,904 in the saved notebook output |
| Dataset file | Not included. The notebook expects `complaints.csv` in Google Drive. |

### Reported evaluation

The values below are copied from the execution output stored in the upstream notebook. The source CSV is absent, so this checkout cannot recompute or independently validate them.

| Category | Precision | Recall | F1 | Test support |
|---|---:|---:|---:|---:|
| Bank Accounts and Services | 0.88 | 0.91 | 0.90 | 1,585 |
| Credit Card Services | 0.85 | 0.84 | 0.85 | 1,586 |
| Credit Reporting | 0.87 | 0.88 | 0.87 | 1,570 |
| Debt Collection | 0.86 | 0.85 | 0.85 | 1,575 |
| Loans | 0.89 | 0.88 | 0.88 | 1,588 |
| **Macro average / accuracy** | **0.87** | **0.87** | **0.87** | **7,904** |

These are notebook-reported results, not a new evaluation. Do not compare them as if they were produced by a fresh run of this repository.

## Installation and local run

Requires Python 3.11 or 3.12. Windows PowerShell:

```powershell
git clone https://github.com/immishra13/-Financial-Complaint-Classifier.git
Set-Location ".\-Financial-Complaint-Classifier"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:STREAMLIT_CONFIG_DIR = "$PWD\.runtime\streamlit"
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = "false"
streamlit run app.py --server.address=127.0.0.1 --server.port=8501
```

The first run downloads required NLTK resources (stopwords, tokenizer, tagger, WordNet, named-entity model, and VADER lexicon) into the ignored `data/nltk_data/` folder. Internet access is required once. Streamlit's runtime config is directed to the ignored `.runtime/` folder to avoid writing into a protected user profile.

Open [http://127.0.0.1:8501](http://127.0.0.1:8501).

For subsequent launches, run `./run.ps1` from PowerShell; it reuses the project environment and local Streamlit/NLTK runtime configuration.

Run the lightweight local checks with:

```powershell
python -m unittest discover -s tests -v
```

## Sample input and expected behavior

Try:

> My UPI transaction failed but the money was deducted from my bank account.

The application returns a live model category and probability distribution, then separately calculates VADER sentiment, a keyword-based priority level, and a category-based team suggestion. Exact outputs depend on the bundled model and preprocessing; the sentiment and priority signals are heuristics.

Other useful checks:

- “I was charged twice for the same credit card transaction and I have not received a refund.”
- “I do not recognize this transaction and believe someone used my account without permission.”

## Project structure

```text
.
├── app.py
├── src/
│   ├── __init__.py
│   ├── analytics.py
│   ├── config.py
│   ├── intelligence.py
│   ├── prediction.py
│   └── preprocessing.py
├── tests/
├── screenshots/
├── .streamlit/config.toml
├── run.ps1
├── complaint_classifier.pkl
├── label_encoder.pkl
├── customer_complaint_NLP_classifier.ipynb
├── requirements.txt
└── README.md
```

## Academic relevance

The implementation demonstrates topics from the NLP syllabus described for this project:

| Topic | Where it appears |
|---|---|
| Regular expressions / preprocessing | Redaction-aware normalization and model-compatible cleanup |
| Tokenization / stopwords | NLTK complaint analysis |
| Stemming / lemmatization | Porter stemmer and POS-aware WordNet lemmatizer |
| N-grams / collocations | Per-complaint bigram and trigram counts; TF-IDF unigrams and bigrams |
| POS tagging | NLTK averaged-perceptron tagger |
| Semantic signals / sentiment | VADER lexicon scores (not a contextual or finance-trained model) |
| Named entity recognition | NLTK pretrained named-entity chunker |
| Text classification | TF-IDF + multiclass Logistic Regression |
| Explainability | Linear coefficient contributions against the next-best class |

HMM, CRF, maximum-entropy sequence tagging, Word Sense Disambiguation, and question answering are not implemented because the supplied model/data do not support them and they are not needed for this prototype.

## Limitations and future work

- The CFPB CSV is not included, which prevents local retraining, full-dataset analytics, and independent evaluation.
- The classifier always selects one of five financial classes. Non-financial complaints can be mislabeled; confidence is not a guarantee of correctness.
- The original preprocessing removes every `x` character in classifier input. This is retained for model compatibility and is documented in the NLP view.
- Stopword removal follows the source pipeline and can remove negators such as “not”, which may erase useful meaning for classification.
- VADER is general-purpose and may label a complaint unexpectedly (for example, positive terms such as “refund” can offset negative language).
- Priority keywords and category-to-team mapping are transparent rules. They have not been clinically, operationally, or legally validated.
- NLTK POS and NER models are general English models and can be inaccurate for financial entities.
- Future evaluation should use the original dataset or a new authorized dataset, train/test splits without leakage, and domain-specific validation before any deployment.

## Provenance, attribution, and author

The pretrained classifier, label encoder, and training notebook are preserved from [Siya Tambe's customer-complaint-NLP-classifier](https://github.com/Siya-Tambe/customer-complaint-NLP-classifier). This repository adds the FCI interface, modular NLP analysis, coefficient-based explanation, session analytics, and documented rule-based priority/routing.

The inspected upstream repository did not contain a `LICENSE` file. Attribution is retained, but this project does not grant rights to upstream artifacts. Confirm redistribution permission with the upstream author before reusing the model or notebook beyond the intended academic context.

**Developer presentation credit:** Ankur Mishra
CSE – Artificial Intelligence & Machine Learning
University of Mumbai

## References

- [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
- [NLTK documentation](https://www.nltk.org/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [VADER: Hutto & Gilbert (2014)](https://ojs.aaai.org/index.php/ICWSM/article/view/14550)
- [Upstream classifier repository](https://github.com/Siya-Tambe/customer-complaint-NLP-classifier)
