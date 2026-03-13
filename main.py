"""
main.py
-------
Full pipeline orchestrator.

Run modes:
  python main.py --mock        → Use mock data (no internet, no API keys needed)
  python main.py --live        → Fetch real news from NewsAPI + GDELT
  python main.py --simulate "Port of Bandar Abbas blocked by military"

Pipeline stages:
  1. Data Ingestion   (NewsAPI / GDELT / mock CSV)
  2. NLP Inference    (NER → Zero-shot → FinBERT)
  3. Risk Scoring     (impact formula with time decay)
  4. Alerting         (Slack / Telegram / Email if score > threshold)
"""

import argparse
import logging
import pandas as pd
from pathlib import Path

from pipeline.data_ingestion import NewsIngester
from pipeline.nlp_pipeline import NLPPipeline
from pipeline.risk_scoring import RiskScoringEngine
from utils.alerting import dispatch_alerts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ── Configuration (edit these or load from .env) ──────────────────────────────
CONFIG = {
    "news_api_key": None,       # Get free key at https://newsapi.org/register
    "alert_threshold": 70,      # Risk score 0-100 to trigger alerts
    "alert_channels": {
        # Uncomment and fill to enable alerts:
        # "slack":    {"webhook_url": "https://hooks.slack.com/services/YOUR/WEBHOOK"},
        # "telegram": {"bot_token": "YOUR_BOT_TOKEN", "chat_id": "YOUR_CHAT_ID"},
        # "email":    {"smtp_host": "smtp.gmail.com", "smtp_port": 587,
        #              "sender_email": "you@gmail.com", "sender_password": "app-pass",
        #              "recipient_email": "manager@company.com"},
    },
    "output_path": "data/latest_scores.csv",
}


def run_pipeline(use_mock: bool = True) -> pd.DataFrame:
    """Run the full ingestion → NLP → scoring pipeline."""
    logger.info("=" * 60)
    logger.info("🚀 Starting Supplier Risk Assessment Pipeline")
    logger.info("=" * 60)

    # ── Stage 1: Data Ingestion ───────────────────────────────────────────────
    logger.info("\n[STAGE 1] Data Ingestion")
    ingester = NewsIngester(
        db_path="data/news.db",
        news_api_key=CONFIG["news_api_key"]
    )
    news_df = ingester.run(use_mock=use_mock)
    logger.info(f"  → {len(news_df)} articles available in DB")

    # ── Stage 2: NLP Inference ────────────────────────────────────────────────
    logger.info("\n[STAGE 2] NLP Inference (NER + Zero-shot + FinBERT)")
    nlp = NLPPipeline()
    nlp_results = nlp.process_dataframe(news_df)
    nlp_df = nlp.results_to_dataframe(nlp_results)
    nlp_df.to_csv("data/nlp_results.csv", index=False)
    logger.info(f"  → Processed {len(nlp_df)} articles")
    logger.info(f"  → Articles with matched suppliers: {nlp_df['matched_suppliers'].notna().sum()}")

    # ── Stage 3: Risk Scoring ─────────────────────────────────────────────────
    logger.info("\n[STAGE 3] Risk Scoring Engine")
    engine = RiskScoringEngine(suppliers_path="data/suppliers.csv")
    engine.update_supplier_scores(nlp_df, news_df=news_df)
    summary_df = engine.get_summary_df()
    summary_df.to_csv(CONFIG["output_path"], index=False)
    logger.info(f"  → Scores saved to {CONFIG['output_path']}")

    # Print summary table
    print("\n" + "─" * 65)
    print(f"{'SUPPLIER':<30} {'COUNTRY':<12} {'SCORE':>6}  {'LEVEL':<10}")
    print("─" * 65)
    for _, row in summary_df.iterrows():
        level_icon = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢"}.get(
            row["risk_level"], "⚪"
        )
        print(
            f"{row['name']:<30} {row['country']:<12} "
            f"{row['risk_score']:>5.1f}  {level_icon} {row['risk_level']}"
        )
    print("─" * 65)

    # ── Stage 4: Alerting ─────────────────────────────────────────────────────
    logger.info("\n[STAGE 4] Checking Alert Thresholds")
    alerts = engine.get_alerts(threshold=CONFIG["alert_threshold"])
    if alerts:
        logger.warning(f"  ⚠️  {len(alerts)} supplier(s) above threshold {CONFIG['alert_threshold']}")
        if CONFIG["alert_channels"]:
            dispatch_alerts(alerts, CONFIG["alert_channels"])
        else:
            logger.info("  → No alert channels configured (see CONFIG in main.py)")
    else:
        logger.info(f"  → All suppliers below threshold {CONFIG['alert_threshold']} ✅")

    logger.info("\n✅ Pipeline complete.")
    return summary_df


def run_simulation(headline: str) -> None:
    """What-If simulation: process a single custom headline."""
    logger.info(f"\n🔬 SIMULATION MODE: \"{headline}\"")
    nlp = NLPPipeline()
    result = nlp.process_article("SIM_001", headline, headline)
    nlp_df = nlp.results_to_dataframe([result])

    engine = RiskScoringEngine(suppliers_path="data/suppliers.csv")
    engine.update_supplier_scores(nlp_df)
    summary = engine.get_summary_df()

    print(f"\n📰 Headline: \"{headline}\"")
    print(f"   Risk Category : {result.risk_category} ({result.risk_confidence:.0%} confidence)")
    print(f"   Sentiment     : {result.sentiment} ({result.sentiment_score:.0%})")
    print(f"   Locations NER : {result.entities_loc}")
    print(f"   Matched Suppliers: {result.matched_suppliers}")
    print("\n── Supplier Impact ────────────────────────────────────")
    for _, row in summary.iterrows():
        baseline = float(
            pd.read_csv("data/suppliers.csv")
            .set_index("supplier_id")
            .loc[row["supplier_id"], "risk_baseline"]
        )
        delta = row["risk_score"] - baseline
        if delta > 1:
            print(
                f"  ⬆  {row['name']}: {baseline:.0f} → {row['risk_score']:.1f} "
                f"(+{delta:.1f}) [{row['risk_level']}]"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Supplier Risk Assessment Pipeline")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--mock", action="store_true", default=True,
                       help="Use mock data (default, works offline)")
    group.add_argument("--live", action="store_true",
                       help="Fetch live news from NewsAPI + GDELT")
    group.add_argument("--simulate", type=str, metavar="HEADLINE",
                       help="Run What-If simulation with a custom headline")
    args = parser.parse_args()

    if args.simulate:
        run_simulation(args.simulate)
    elif args.live:
        run_pipeline(use_mock=False)
    else:
        run_pipeline(use_mock=True)
