"""
risk_scoring.py
---------------
Converts raw NLP output into actionable Risk Scores (0–100) per supplier.

Scoring formula:
  Raw Score = Sentiment Weight × Category Weight × Relevance Multiplier
  Final Score = Raw Score × Time Decay + Baseline Risk

Risk levels:
  0–25   → LOW    (green)
  26–50  → MEDIUM (yellow)
  51–75  → HIGH   (orange)
  76–100 → CRITICAL (red)
"""

import pandas as pd
import numpy as np
import json
import logging
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Weights per risk category (business judgment call) ───────────────────────
CATEGORY_WEIGHTS = {
    "Geopolitical Tension":  1.00,   # Highest impact on supply chain
    "Natural Disaster":      0.90,
    "Labor Strike":          0.80,
    "Logistics Delay":       0.75,
    "Financial Bankruptcy":  0.70,
    "Regulatory Change":     0.55,
    "Cybersecurity Threat":  0.60,
    "Unknown":               0.30,
}

# ── Sentiment to numeric weight mapping ──────────────────────────────────────
SENTIMENT_WEIGHTS = {
    "negative": 1.0,    # Full penalty for negative news
    "neutral":  0.3,    # Slight concern for neutral news
    "positive": -0.2,   # Slight score reduction for positive news (good news)
}

# ── Risk level thresholds ─────────────────────────────────────────────────────
RISK_LEVELS = {
    "CRITICAL": (76, 100),
    "HIGH":     (51, 75),
    "MEDIUM":   (26, 50),
    "LOW":      (0,  25),
}

RISK_COLORS = {
    "CRITICAL": "#e63946",
    "HIGH":     "#f4a261",
    "MEDIUM":   "#e9c46a",
    "LOW":      "#2a9d8f",
}


@dataclass
class SupplierRiskState:
    supplier_id: str
    supplier_name: str
    country: str
    current_score: float
    risk_level: str
    risk_color: str
    contributing_news: list[dict] = field(default_factory=list)
    score_history: list[dict] = field(default_factory=list)
    last_updated: str = ""


class RiskScoringEngine:
    def __init__(self, suppliers_path: str = "data/suppliers.csv"):
        self.suppliers = pd.read_csv(suppliers_path)
        self.supplier_states: dict[str, SupplierRiskState] = {}
        self._init_states()

    def _init_states(self):
        """Initialize all suppliers at their baseline risk."""
        for _, row in self.suppliers.iterrows():
            sid = row["supplier_id"]
            self.supplier_states[sid] = SupplierRiskState(
                supplier_id=sid,
                supplier_name=row["name"],
                country=row["country"],
                current_score=float(row["risk_baseline"]),
                risk_level=self._score_to_level(float(row["risk_baseline"])),
                risk_color=self._score_to_color(float(row["risk_baseline"])),
                last_updated=datetime.utcnow().isoformat()
            )
        logger.info(f"Initialized {len(self.supplier_states)} supplier risk states.")

    def _score_to_level(self, score: float) -> str:
        for level, (low, high) in RISK_LEVELS.items():
            if low <= score <= high:
                return level
        return "LOW"

    def _score_to_color(self, score: float) -> str:
        return RISK_COLORS[self._score_to_level(score)]

    def compute_article_impact(
        self,
        risk_category: str,
        risk_confidence: float,
        sentiment: str,
        sentiment_score: float,
        published_at: str = None,
    ) -> float:
        """
        Core formula:
          impact = category_weight × sentiment_weight × confidence × time_decay × 100

        Time decay: recent news (< 24h) = 1.0, drops to 0.1 after 7 days.
        This ensures stale news has progressively less impact.
        """
        cat_w = CATEGORY_WEIGHTS.get(risk_category, 0.30)
        sent_w = SENTIMENT_WEIGHTS.get(sentiment, 0.30)

        # Time decay calculation
        time_decay = 1.0
        if published_at:
            try:
                pub_dt = pd.to_datetime(published_at, utc=True)
                now = pd.Timestamp.utcnow()
                hours_old = (now - pub_dt).total_seconds() / 3600
                # Exponential decay: half-life = 48 hours
                time_decay = max(0.1, np.exp(-0.0144 * hours_old))
            except Exception:
                time_decay = 0.8  # fallback if date parsing fails

        impact = cat_w * sent_w * risk_confidence * time_decay * 100
        return round(float(impact), 2)

    def update_supplier_scores(
        self,
        nlp_results_df: pd.DataFrame,
        news_df: pd.DataFrame = None
    ) -> dict[str, SupplierRiskState]:
        """
        Main scoring method.
        Takes NLP results DataFrame and updates supplier risk states.

        nlp_results_df expected columns:
          news_id, matched_suppliers, risk_category, risk_confidence,
          sentiment, sentiment_score, title
        """
        # Reset scores to baseline before recomputing
        for sid, state in self.supplier_states.items():
            baseline = float(
                self.suppliers.loc[
                    self.suppliers["supplier_id"] == sid, "risk_baseline"
                ].values[0]
            )
            state.current_score = baseline
            state.contributing_news = []

        # Build news date lookup if news_df provided
        date_lookup = {}
        if news_df is not None:
            for _, row in news_df.iterrows():
                date_lookup[str(row.get("id", row.get("news_id", "")))] = str(
                    row.get("published_at", "")
                )

        # Process each NLP result
        for _, row in nlp_results_df.iterrows():
            matched_raw = row.get("matched_suppliers", "")
            if not matched_raw or pd.isna(matched_raw):
                continue

            matched_ids = [s.strip() for s in str(matched_raw).split(",") if s.strip()]
            if not matched_ids:
                continue

            published_at = date_lookup.get(str(row.get("news_id", "")), "")
            impact = self.compute_article_impact(
                risk_category=row.get("risk_category", "Unknown"),
                risk_confidence=float(row.get("risk_confidence", 0.5)),
                sentiment=row.get("sentiment", "neutral"),
                sentiment_score=float(row.get("sentiment_score", 0.5)),
                published_at=published_at,
            )

            for sid in matched_ids:
                if sid not in self.supplier_states:
                    continue
                state = self.supplier_states[sid]
                # Accumulate impact on top of baseline (cap at 100)
                state.current_score = min(100.0, state.current_score + impact)
                state.contributing_news.append({
                    "news_id": row.get("news_id"),
                    "title": row.get("title", ""),
                    "risk_category": row.get("risk_category"),
                    "sentiment": row.get("sentiment"),
                    "impact_added": impact,
                })

        # Finalize: round scores, compute risk levels and colors
        for sid, state in self.supplier_states.items():
            state.current_score = round(state.current_score, 1)
            state.risk_level = self._score_to_level(state.current_score)
            state.risk_color = self._score_to_color(state.current_score)
            state.last_updated = datetime.utcnow().isoformat()

        logger.info("✅ Risk scores updated for all suppliers.")
        return self.supplier_states

    def get_summary_df(self) -> pd.DataFrame:
        """Return a clean summary DataFrame for dashboard use."""
        rows = []
        suppliers_indexed = self.suppliers.set_index("supplier_id")
        for sid, state in self.supplier_states.items():
            sup = suppliers_indexed.loc[sid]
            rows.append({
                "supplier_id": sid,
                "name": state.supplier_name,
                "country": state.country,
                "product_category": sup.get("product_category", ""),
                "risk_score": state.current_score,
                "risk_level": state.risk_level,
                "risk_color": state.risk_color,
                "lat": float(sup.get("lat", 0)),
                "lon": float(sup.get("lon", 0)),
                "contributing_news_count": len(state.contributing_news),
                "last_updated": state.last_updated,
                "shipping_route": sup.get("shipping_route", ""),
                "annual_value_usd": sup.get("annual_value_usd", 0),
            })
        return pd.DataFrame(rows).sort_values("risk_score", ascending=False)

    def get_alerts(self, threshold: int = 70) -> list[dict]:
        """Return suppliers whose risk score exceeds threshold (for alerting)."""
        alerts = []
        for sid, state in self.supplier_states.items():
            if state.current_score >= threshold:
                alerts.append({
                    "supplier_id": sid,
                    "name": state.supplier_name,
                    "score": state.current_score,
                    "level": state.risk_level,
                    "top_news": state.contributing_news[:2],
                })
        alerts.sort(key=lambda x: x["score"], reverse=True)
        return alerts

    def process_single_headline(self, headline: str) -> pd.DataFrame:
        """
        'What-If' simulation: process a single custom headline and return
        impact per supplier. Used by dashboard's Simulate feature.
        """
        from pipeline.nlp_pipeline import NLPPipeline, GEO_SUPPLIER_MAP
        pipe = NLPPipeline()
        result = pipe.process_article("SIM_001", headline, headline)
        df = pipe.results_to_dataframe([result])
        return df


if __name__ == "__main__":
    # Demo: load mock NLP results and compute scores
    mock_nlp = pd.DataFrame([
        {"news_id": "N001", "title": "US Imposes Sanctions Near Iran", "matched_suppliers": "SUP002",
         "risk_category": "Geopolitical Tension", "risk_confidence": 0.92,
         "sentiment": "negative", "sentiment_score": 0.95},
        {"news_id": "N002", "title": "Taiwan Earthquake", "matched_suppliers": "SUP001",
         "risk_category": "Natural Disaster", "risk_confidence": 0.88,
         "sentiment": "negative", "sentiment_score": 0.85},
        {"news_id": "N003", "title": "Bangladesh Strike", "matched_suppliers": "SUP003",
         "risk_category": "Labor Strike", "risk_confidence": 0.79,
         "sentiment": "negative", "sentiment_score": 0.78},
        {"news_id": "N009", "title": "Rotterdam Port Labor Agreement", "matched_suppliers": "SUP004",
         "risk_category": "Logistics Delay", "risk_confidence": 0.65,
         "sentiment": "positive", "sentiment_score": 0.82},
    ])

    engine = RiskScoringEngine(suppliers_path="data/suppliers.csv")
    engine.update_supplier_scores(mock_nlp)
    summary = engine.get_summary_df()

    print("\n── Supplier Risk Scores ────────────────────────────────")
    print(summary[["name", "country", "risk_score", "risk_level"]].to_string(index=False))

    alerts = engine.get_alerts(threshold=50)
    if alerts:
        print(f"\n🚨 ALERTS ({len(alerts)} suppliers above threshold):")
        for a in alerts:
            print(f"  [{a['level']}] {a['name']}: {a['score']}/100")
