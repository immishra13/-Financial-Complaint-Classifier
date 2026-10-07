"""Shared model metadata and transparent routing rules."""

APP_NAME = "Financial Complaint Intelligence"
TAGLINE = "Turn customer complaints into actionable intelligence."
SOURCE_REPOSITORY = "https://github.com/Siya-Tambe/customer-complaint-NLP-classifier"

CATEGORY_INFO = {
    "Bank Accounts and Services": {
        "icon": "◉",
        "description": "Account access, deposits, transfers, and banking services.",
        "department": "Banking Support",
    },
    "Credit Card Services": {
        "icon": "▤",
        "description": "Card billing, transactions, disputes, and account servicing.",
        "department": "Card Services",
    },
    "Credit Reporting": {
        "icon": "▥",
        "description": "Credit bureau files, reporting errors, and report disputes.",
        "department": "Credit Reporting Disputes",
    },
    "Debt Collection": {
        "icon": "◷",
        "description": "Collection activity, debt validity, and collector conduct.",
        "department": "Debt Resolution",
    },
    "Loans": {
        "icon": "⌂",
        "description": "Mortgage, personal, auto, and student loan servicing.",
        "department": "Loan Servicing",
    },
}

# Values below are taken from the output saved in the source notebook.
# The original CSV is not in this repository, so these metrics cannot be
# independently reproduced from this checkout.
NOTEBOOK_EVALUATION = {
    "test_rows": 7904,
    "accuracy": 0.870,
    "macro_precision": 0.87,
    "macro_recall": 0.87,
    "macro_f1": 0.87,
    "classes": {
        "Bank Accounts and Services": {"precision": 0.88, "recall": 0.91, "f1": 0.90, "support": 1585},
        "Credit Card Services": {"precision": 0.85, "recall": 0.84, "f1": 0.85, "support": 1586},
        "Credit Reporting": {"precision": 0.87, "recall": 0.88, "f1": 0.87, "support": 1570},
        "Debt Collection": {"precision": 0.86, "recall": 0.85, "f1": 0.85, "support": 1575},
        "Loans": {"precision": 0.89, "recall": 0.88, "f1": 0.88, "support": 1588},
    },
}

NOTEBOOK_DATA = {
    "raw_rows_loaded": 150000,
    "balanced_rows": 40000,
    "rows_after_short_text_filter": 39519,
    "train_rows": 31615,
    "test_rows": 7904,
    "classes": 5,
    "source": "CFPB Consumer Complaint Database; original notebook loads complaints.csv from Google Drive.",
}
