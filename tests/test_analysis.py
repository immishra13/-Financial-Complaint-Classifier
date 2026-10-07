import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.intelligence import priority, sentiment
from src.prediction import analyze_complaint, load_artifacts
from src.preprocessing import analyze_text, clean_for_model


class ComplaintAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline, cls.encoder = load_artifacts()

    def test_supplied_model_classifies_financial_examples(self):
        examples = [
            ("My UPI transaction failed but the money was deducted from my bank account.", "Bank Accounts and Services"),
            ("I was charged twice for the same credit card transaction and I have not received a refund.", "Credit Card Services"),
        ]
        for text, expected in examples:
            with self.subTest(text=text):
                result = analyze_complaint(text, self.pipeline, self.encoder)
                self.assertEqual(result["category"], expected)
                self.assertGreaterEqual(result["confidence"], 0.0)
                self.assertLessEqual(result["confidence"], 1.0)
                self.assertAlmostEqual(sum(row["probability"] for row in result["probabilities"]), 1.0, places=5)

    def test_nlp_outputs_are_real_and_keep_ordinary_words_in_readable_view(self):
        result = analyze_text("My extra card charge was not corrected by Experian.")
        self.assertIn("extra", result["cleaned_text"])
        self.assertIn("experian", result["cleaned_text"])
        self.assertIn("my", result["stopwords_removed"])
        self.assertTrue(result["pos_tags"])
        self.assertTrue(result["lemmas"])
        self.assertTrue(result["bigrams"])
        entities = analyze_text("John Smith at Bank of America disputed a loan payment.")["entities"]
        self.assertTrue(any(entity["text"] == "John Smith" and entity["label"] == "PERSON" for entity in entities))
        # Preserve the inherited model's historical preprocessing for vocabulary parity.
        self.assertIn("etra", clean_for_model("extra"))

    def test_priority_and_sentiment_are_explicitly_separate_heuristics(self):
        risk = priority("I do not recognize this unauthorized transaction.")
        mood = sentiment("I do not recognize this unauthorized transaction.")
        self.assertEqual(risk["level"], "High")
        self.assertIn("unauthorized", risk["matched_terms"])
        self.assertEqual(risk["method"].split(";")[0], "Transparent keyword rules")
        self.assertEqual(mood["method"], "VADER sentiment lexicon")
        self.assertIn(mood["label"], {"Positive", "Neutral", "Negative"})


if __name__ == "__main__":
    unittest.main()
