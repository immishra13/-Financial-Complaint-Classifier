"""Tokenization and linguistic analysis for a single complaint."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NLTK_DATA_DIR = PROJECT_ROOT / "data" / "nltk_data"
NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)
if str(NLTK_DATA_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DATA_DIR))

RESOURCES = {
    "stopwords": "corpora/stopwords",
    "punkt_tab": "tokenizers/punkt_tab/english/",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng/",
    "wordnet": "corpora/wordnet.zip",
    "omw-1.4": "corpora/omw-1.4.zip",
    "maxent_ne_chunker_tab": "chunkers/maxent_ne_chunker_tab/english_ace_multiclass/",
    "words": "corpora/words",
    "vader_lexicon": "sentiment/vader_lexicon.zip",
}


def ensure_nltk_resources() -> None:
    """Fetch missing NLTK data into this checkout, never the user profile."""
    for package, resource in RESOURCES.items():
        try:
            nltk.data.find(resource)
        except LookupError:
            if not nltk.download(package, download_dir=str(NLTK_DATA_DIR), quiet=True):
                raise RuntimeError(
                    f"Could not download the NLTK resource '{package}'. "
                    f"Check network access and retry. Resource folder: {NLTK_DATA_DIR}"
                )
            nltk.data.find(resource)


def _normalize_redactions(text: str) -> str:
    # CFPB exports redact values as XXXX. Preserve ordinary words such as "extra".
    return re.sub(r"\bX{2,}\b", " ", text, flags=re.IGNORECASE)


def clean_for_model(text: str, stop_words: set[str] | None = None) -> str:
    """Reproduce the original notebook's normalization for model compatibility.

    The inherited ``x+`` rule also removes x characters inside ordinary words.
    It is retained only for the saved model because its training data was processed
    with that rule; the NLP-insights view uses a readable redaction-aware variant.
    """
    if stop_words is None:
        stop_words = set(stopwords.words("english"))
    normalized = re.sub(r"x+", "", text.lower())
    normalized = re.sub(r"[^a-zA-Z\s]", " ", normalized)
    words = re.sub(r"\s+", " ", normalized).strip().split()
    return " ".join(word for word in words if word not in stop_words and len(word) > 2)


def _wordnet_pos(tag: str) -> str:
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def analyze_text(text: str) -> dict:
    """Return interpretable token, morphology, n-gram, POS, and NER results."""
    ensure_nltk_resources()
    stop_words = set(stopwords.words("english"))
    normalized = _normalize_redactions(text).lower()
    normalized = re.sub(r"[^a-zA-Z\\s]", " ", normalized)
    tokens = [token for token in word_tokenize(normalized) if token.isalpha()]
    filtered = [token for token in tokens if token not in stop_words and len(token) > 2]
    cleaned = " ".join(filtered)
    tagged = nltk.pos_tag(filtered)
    lemmatizer = WordNetLemmatizer()
    lemmas = [lemmatizer.lemmatize(token, _wordnet_pos(tag)) for token, tag in tagged]
    stems = [PorterStemmer().stem(token) for token in filtered]

    # NER needs original capitalization and stopwords; use a separate tagged stream.
    ner_tokens = [token for token in word_tokenize(_normalize_redactions(text)) if token.isalpha()]
    ner_tagged = nltk.pos_tag(ner_tokens)
    chunk_tree = nltk.ne_chunk(ner_tagged, binary=False)
    entities = []
    for chunk in chunk_tree:
        if hasattr(chunk, "label"):
            entities.append({
                "text": " ".join(token for token, _ in chunk.leaves()),
                "label": chunk.label(),
            })

    bigrams = Counter(zip(filtered, filtered[1:]))
    trigrams = Counter(zip(filtered, filtered[1:], filtered[2:]))
    pos_names = {
        "NN": "NOUN", "NNS": "NOUN", "NNP": "PROPER NOUN", "NNPS": "PROPER NOUN",
        "VB": "VERB", "VBD": "VERB", "VBG": "VERB", "VBN": "VERB", "VBP": "VERB", "VBZ": "VERB",
        "JJ": "ADJECTIVE", "JJR": "ADJECTIVE", "JJS": "ADJECTIVE",
        "RB": "ADVERB", "RBR": "ADVERB", "RBS": "ADVERB",
    }

    return {
        "cleaned_text": cleaned,
        "tokens": tokens,
        "filtered_tokens": filtered,
        "stopwords_removed": [token for token in tokens if token in stop_words],
        "lemmas": lemmas,
        "stems": stems,
        "pos_tags": [(token, pos_names.get(tag, tag)) for token, tag in tagged],
        "entities": entities,
        "bigrams": [(" ".join(gram), count) for gram, count in bigrams.most_common(12)],
        "trigrams": [(" ".join(gram), count) for gram, count in trigrams.most_common(8)],
    }
