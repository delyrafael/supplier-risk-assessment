"""
nlp_pipeline.py
---------------
Three-stage NLP inference engine:
  Stage 1 — spaCy NER: extract locations & organizations from news text
  Stage 2 — Zero-Shot Classification: categorize risk type (no training needed)
  Stage 3 — FinBERT Sentiment: financial-domain sentiment scoring

Models used (all free via HuggingFace & spaCy):
  - spacy: en_core_web_sm
  - facebook/bart-large-mnli  (zero-shot)
  - ProsusAI/finbert           (financial sentiment)
"""

import spacy
import pandas as pd
import logging
from transformers import pipeline
from dataclasses import dataclass, field

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Risk categories for Zero-Shot classification ─────────────────────────────
RISK_LABELS = [
    "Geopolitical Tension",
    "Natural Disaster",
    "Financial Bankruptcy",
    "Labor Strike",
    "Logistics Delay",
    "Regulatory Change",
    "Cybersecurity Threat"
]

# ── Geo-entity to supplier mapping (country/region keywords → supplier IDs) ──
# This acts as the "relevance bridge" between news entities and your suppliers.
GEO_SUPPLIER_MAP = {
    "taiwan":       ["SUP001"],
    "hsinchu":      ["SUP001"],
    "saudi":        ["SUP002"],
    "dammam":       ["SUP002"],
    "hormuz":       ["SUP002"],
    "persian gulf": ["SUP002"],
    "iran":         ["SUP002"],
    "bangladesh":   ["SUP003"],
    "dhaka":        ["SUP003"],
    "netherlands":  ["SUP004"],
    "rotterdam":    ["SUP004"],
    "china":        ["SUP005"],
    "shanghai":     ["SUP005"],
    "south china":  ["SUP005"],
    "india":        ["SUP006"],
    "mumbai":       ["SUP006"],
    "turkey":       ["SUP007"],
    "istanbul":     ["SUP007"],
    "bosphorus":    ["SUP007"],
    "nigeria":      ["SUP008"],
    "lagos":        ["SUP008"],
    "red sea":      ["SUP002", "SUP006", "SUP008"],  # shared route risk
    "suez":         ["SUP002", "SUP004", "SUP006"],
}


@dataclass
class NLPResult:
    news_id: str
    title: str
    entities_loc: list[str] = field(default_factory=list)
    entities_org: list[str] = field(default_factory=list)
    matched_suppliers: list[str] = field(default_factory=list)
    risk_category: str = "Unknown"
    risk_confidence: float = 0.0
    sentiment: str = "neutral"
    sentiment_score: float = 0.0
    raw_text: str = ""


class NLPPipeline:
    def __init__(self):
        self._nlp = None          # spaCy model (lazy load)
        self._zero_shot = None    # HuggingFace zero-shot pipeline (lazy load)
        self._finbert = None      # FinBERT pipeline (lazy load)

    # ── Lazy loaders (avoid loading all models at import time) ────────────────
    @property
    def nlp(self):
        if self._nlp is None:
            logger.info("Loading spaCy model (en_core_web_sm)...")
            try:
                self._nlp = spacy.load("en_core_web_sm")
            except OSError:
                logger.error(
                    "spaCy model not found. Run: python -m spacy download en_core_web_sm"
                )
                raise
        return self._nlp

    @property
    def zero_shot(self):
        if self._zero_shot is None:
            logger.info("Loading Zero-Shot model (facebook/bart-large-mnli)...")
            self._zero_shot = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",
                device=-1  # CPU; change to 0 if you have CUDA GPU
            )
        return self._zero_shot

    @property
    def finbert(self):
        if self._finbert is None:
            logger.info("Loading FinBERT model (ProsusAI/finbert)...")
            self._finbert = pipeline(
                "text-classification",
                model="ProsusAI/finbert",
                device=-1
            )
        return self._finbert

    # ── Stage 1: Named Entity Recognition ────────────────────────────────────
    def extract_entities(self, text: str) -> tuple[list[str], list[str]]:
        """
        Returns (locations, organizations) found in text using spaCy NER.
        Entity labels used: GPE (countries/cities), LOC (regions), ORG (companies).
        """
        doc = self.nlp(text)
        locations = list({
            ent.text for ent in doc.ents if ent.label_ in ("GPE", "LOC")
        })
        orgs = list({
            ent.text for ent in doc.ents if ent.label_ == "ORG"
        })
        return locations, orgs

    def match_suppliers(self, locations: list[str], text: str) -> list[str]:
        """
        Map extracted geo-entities to supplier IDs using GEO_SUPPLIER_MAP.
        Also does a broad keyword scan on full text for safety.
        """
        matched = set()
        combined = " ".join(locations).lower() + " " + text.lower()

        for keyword, supplier_ids in GEO_SUPPLIER_MAP.items():
            if keyword in combined:
                matched.update(supplier_ids)

        return list(matched)

    # ── Stage 2: Zero-Shot Risk Classification ───────────────────────────────
    def classify_risk(self, text: str) -> tuple[str, float]:
        """
        Returns (top_risk_label, confidence_score) using zero-shot classification.
        No training data required — works out of the box on any text.
        """
        # Truncate to 512 tokens to stay within model limits
        truncated = text[:800]
        result = self.zero_shot(truncated, RISK_LABELS, multi_label=False)
        top_label = result["labels"][0]
        top_score = result["scores"][0]
        return top_label, round(float(top_score), 4)

    # ── Stage 3: FinBERT Sentiment Analysis ──────────────────────────────────
    def analyze_sentiment(self, text: str) -> tuple[str, float]:
        """
        Returns (sentiment_label, score) using FinBERT.
        FinBERT outputs: 'positive', 'negative', 'neutral'
        This is calibrated for financial/business news — far better than
        generic VADER or TextBlob for supply chain risk assessment.
        """
        truncated = text[:512]
        result = self.finbert(truncated)[0]
        label = result["label"].lower()   # 'positive' / 'negative' / 'neutral'
        score = round(float(result["score"]), 4)
        return label, score

    # ── Main inference method ─────────────────────────────────────────────────
    def process_article(self, news_id: str, title: str, content: str) -> NLPResult:
        """Run all three NLP stages on a single article."""
        full_text = f"{title}. {content}"

        # Stage 1 — NER
        locations, orgs = self.extract_entities(full_text)
        matched_suppliers = self.match_suppliers(locations, full_text)

        # Stage 2 — Zero-shot classification
        risk_category, risk_confidence = self.classify_risk(full_text)

        # Stage 3 — FinBERT sentiment
        sentiment, sentiment_score = self.analyze_sentiment(full_text)

        return NLPResult(
            news_id=news_id,
            title=title,
            entities_loc=locations,
            entities_org=orgs,
            matched_suppliers=matched_suppliers,
            risk_category=risk_category,
            risk_confidence=risk_confidence,
            sentiment=sentiment,
            sentiment_score=sentiment_score,
            raw_text=full_text[:300]
        )

    def process_dataframe(self, df: pd.DataFrame) -> list[NLPResult]:
        """Batch process a DataFrame of articles. Expects columns: id, title, content."""
        results = []
        total = len(df)
        for i, row in df.iterrows():
            logger.info(f"Processing article {i+1}/{total}: {row['title'][:60]}...")
            result = self.process_article(
                news_id=str(row.get("id", i)),
                title=str(row.get("title", "")),
                content=str(row.get("content", ""))
            )
            results.append(result)
        return results

    def results_to_dataframe(self, results: list[NLPResult]) -> pd.DataFrame:
        """Convert list of NLPResult objects to a flat DataFrame."""
        rows = []
        for r in results:
            rows.append({
                "news_id": r.news_id,
                "title": r.title,
                "entities_loc": ", ".join(r.entities_loc),
                "entities_org": ", ".join(r.entities_org),
                "matched_suppliers": ", ".join(r.matched_suppliers),
                "risk_category": r.risk_category,
                "risk_confidence": r.risk_confidence,
                "sentiment": r.sentiment,
                "sentiment_score": r.sentiment_score,
            })
        return pd.DataFrame(rows)


if __name__ == "__main__":
    import json
    # Quick test on a single headline
    pipe = NLPPipeline()
    result = pipe.process_article(
        news_id="TEST_001",
        title="US Imposes New Maritime Sanctions Near Iran",
        content=(
            "The United States has announced new maritime sanctions targeting shipping "
            "vessels near the Strait of Hormuz following escalating military tensions "
            "with Iran. Several tankers have been warned to reroute."
        )
    )
    print("\n── NLP Result ───────────────────────────────────────")
    print(f"  Locations found : {result.entities_loc}")
    print(f"  Orgs found      : {result.entities_org}")
    print(f"  Matched suppliers: {result.matched_suppliers}")
    print(f"  Risk category   : {result.risk_category} ({result.risk_confidence:.0%})")
    print(f"  Sentiment       : {result.sentiment} ({result.sentiment_score:.0%})")
