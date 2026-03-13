# 🌐 Supplier Risk Assessment — NLP Intelligence Platform

> **Portfolio Project** | AI Engineer | Supply Chain Risk Domain  
> *Real-time geopolitical & operational risk scoring for global suppliers using NLP*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![HuggingFace](https://img.shields.io/badge/🤗-Transformers-yellow.svg)](https://huggingface.co/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🎯 Business Context

> *You are an AI Engineer at a multinational manufacturer. Your task: build a system that monitors global news 24/7 and automatically calculates how events like the Iran-US tensions, Strait of Hormuz blockades, or Bangladesh labor strikes affect your 8 key suppliers — before procurement managers even read the news.*

This project demonstrates applied NLP for **Supply Chain Risk Management**, one of the highest-value AI use cases in enterprise today. Events like:
- 🛢️ Houthi attacks on Red Sea shipping (2024) → oil & petrochemical disruptions
- 🏭 China-Taiwan military tensions → global semiconductor shortage risk
- ⚡ Bangladesh garment strikes → textile supply chain halts

...can be detected and scored **automatically** using pre-trained LLMs.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     SUPPLIER RISK PIPELINE                          │
│                                                                     │
│  STAGE 1: Data Ingestion                                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐             │
│  │  NewsAPI     │  │ GDELT Project│  │  Mock CSV    │             │
│  │ (free tier)  │  │  (free, RT)  │  │  (offline)   │             │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘             │
│         └─────────────────┴─────────────────┘                     │
│                            │                                        │
│                     SQLite Database                                 │
│                            │                                        │
│  STAGE 2: NLP Inference                                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐             │
│  │  spaCy NER   │  │  Zero-Shot   │  │   FinBERT    │             │
│  │  (Locations  │  │  (BART-MNLI) │  │  Sentiment   │             │
│  │   & Orgs)    │  │  Risk Cats   │  │  Analysis    │             │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘             │
│         └─────────────────┴─────────────────┘                     │
│                            │                                        │
│  STAGE 3: Risk Scoring Engine                                       │
│  ┌─────────────────────────────────────────────┐                   │
│  │  Score = CatWeight × SentWeight × Confidence│                   │
│  │           × TimeDecay + Baseline            │                   │
│  │  Output: 0–100 per supplier                 │                   │
│  └──────────────────────┬──────────────────────┘                   │
│                          │                                          │
│  STAGE 4: Alerting + Dashboard                                      │
│  ┌──────────────┐  ┌─────┴──────┐  ┌──────────────┐               │
│  │    Slack     │  │  Streamlit │  │   Telegram   │               │
│  │  Webhook     │  │  Dashboard │  │     Bot      │               │
│  └──────────────┘  └────────────┘  └──────────────┘               │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🧠 NLP Models Used

| Stage | Model | Purpose | Library |
|-------|-------|---------|---------|
| NER | `en_core_web_sm` | Extract Locations & Organizations | spaCy |
| Risk Classification | `facebook/bart-large-mnli` | Zero-shot risk categorization | HuggingFace |
| Sentiment | `ProsusAI/finbert` | Financial-domain sentiment scoring | HuggingFace |

**Why FinBERT over VADER/TextBlob?**  
FinBERT is trained on financial news and earnings calls. It correctly interprets phrases like *"supply chain disruption expected"* as **negative**, where generic sentiment models often score it neutral. Critical distinction for SCM risk.

**Why Zero-Shot Classification?**  
No labeled training data required. `facebook/bart-large-mnli` uses natural language inference to classify news into any custom risk categories — immediately deployable for new business domains.

---

## 📁 Project Structure

```
supplier-risk-assessment/
├── app.py                        # Streamlit dashboard (entry point)
├── main.py                       # CLI pipeline orchestrator
├── requirements.txt
│
├── data/
│   ├── suppliers.csv             # Mock supplier master data (8 global suppliers)
│   ├── mock_news.csv             # Sample news articles for offline testing
│   ├── news.db                   # SQLite — fetched articles (auto-generated)
│   ├── nlp_results.csv           # NLP inference output (auto-generated)
│   └── latest_scores.csv         # Current risk scores per supplier (auto-generated)
│
├── pipeline/
│   ├── __init__.py
│   ├── data_ingestion.py         # Stage 1: News fetching (NewsAPI + GDELT + mock)
│   ├── nlp_pipeline.py           # Stage 2: NER + Zero-shot + FinBERT
│   └── risk_scoring.py           # Stage 3: Risk score formula & aggregation
│
└── utils/
    ├── __init__.py
    └── alerting.py               # Stage 4: Slack / Telegram / Email alerts
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/supplier-risk-assessment.git
cd supplier-risk-assessment

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm
```

### 2. Run Pipeline (Offline Mode — No API Keys Needed)

```bash
python main.py --mock
```

Expected output:
```
── Supplier Risk Scores ──────────────────────────────────────────
SUPPLIER                       COUNTRY      SCORE  LEVEL
Gulf Petrochem Solutions       Saudi Arabia  87.3  🔴 CRITICAL
TaiwanChip Electronics         Taiwan        82.1  🔴 CRITICAL
Bangladesh Textile Industries  Bangladesh    68.4  🟠 HIGH
...
```

### 3. Launch Dashboard

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### 4. What-If Simulator

In the dashboard, go to **🔬 What-If Simulator** and type:
> *"Port of Bandar Abbas is blocked due to Iranian military conflict"*

Watch the risk scores update in real-time.

Or via CLI:
```bash
python main.py --simulate "Massive earthquake strikes Taiwan Hsinchu semiconductor zone"
```

---

## 🌐 Live Data Setup (Optional)

### NewsAPI (Free — 100 requests/day)
1. Register at [newsapi.org](https://newsapi.org/register)
2. Set your key in `main.py`:
   ```python
   CONFIG["news_api_key"] = "your_key_here"
   ```
3. Run: `python main.py --live`

### GDELT Project
No key required. Automatically fetches global geopolitical news every 15 minutes.

---

## 🚨 Alerting Configuration

Edit `main.py` → `CONFIG["alert_channels"]`:

### Slack
```python
"slack": {"webhook_url": "https://hooks.slack.com/services/YOUR/WEBHOOK/HERE"}
```
→ Create webhook at [api.slack.com/messaging/webhooks](https://api.slack.com/messaging/webhooks)

### Telegram
```python
"telegram": {"bot_token": "123456:ABC...", "chat_id": "-100123456"}
```
→ Create bot via [@BotFather](https://t.me/BotFather) on Telegram

### Email (Gmail)
```python
"email": {
    "smtp_host": "smtp.gmail.com", "smtp_port": 587,
    "sender_email": "you@gmail.com",
    "sender_password": "your-app-password",  # Not your Gmail password!
    "recipient_email": "manager@company.com"
}
```
→ Enable 2FA on Gmail → Create App Password at [myaccount.google.com/apppasswords](https://myaccount.google.com/apppasswords)

---

## ☁️ Free Deployment Options

### Streamlit Community Cloud
1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect GitHub → select this repo → set `app.py` as entry
4. Free persistent deployment ✅

### Hugging Face Spaces
1. Create a Space at [huggingface.co/spaces](https://huggingface.co/spaces)
2. Select Streamlit SDK
3. Upload project files
4. Free GPU-less inference ✅

---

## 📊 Risk Scoring Formula

```
Article Impact = CategoryWeight × SentimentWeight × Confidence × TimeDecay × 100

TimeDecay = exp(-0.0144 × hours_since_publish)   # Half-life ≈ 48 hours

Supplier Score = Baseline + Σ(Article Impacts for matched news)
```

**Category Weights:**
| Category | Weight |
|----------|--------|
| Geopolitical Tension | 1.00 |
| Natural Disaster | 0.90 |
| Labor Strike | 0.80 |
| Logistics Delay | 0.75 |
| Financial Bankruptcy | 0.70 |
| Cybersecurity Threat | 0.60 |
| Regulatory Change | 0.55 |

**Risk Levels:**
| Score | Level | Action |
|-------|-------|--------|
| 76–100 | 🔴 CRITICAL | Immediate escalation to procurement head |
| 51–75 | 🟠 HIGH | Weekly review, identify backup suppliers |
| 26–50 | 🟡 MEDIUM | Monthly monitoring |
| 0–25 | 🟢 LOW | Routine check |

---

## 🌟 Portfolio Highlights

This project demonstrates:

✅ **Domain Knowledge** — Understand how geopolitics (Iran sanctions, Strait of Hormuz) map to SCM risk  
✅ **Modern NLP** — Zero-shot classification + financial NLP without custom training  
✅ **Production Patterns** — Lazy model loading, time decay, SQLite caching, alerting  
✅ **Full Stack** — Ingestion → Inference → Scoring → Dashboard → Alerting  
✅ **Cost-Effective** — Runs entirely on free APIs + CPU inference, no GPU needed  
✅ **Deployable** — One-click deploy to Streamlit Cloud or Hugging Face Spaces  

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| NLP Inference | HuggingFace Transformers |
| NER | spaCy |
| Dashboard | Streamlit |
| Visualization | Plotly |
| Database | SQLite |
| Data | pandas, numpy |
| News APIs | NewsAPI, GDELT |
| Alerting | Slack API, Telegram Bot API, SMTP |

---

## 📄 License

MIT License — Free to use for portfolio and learning purposes.

---

*Built as a portfolio project demonstrating AI/NLP applied to Supply Chain Risk Management.*
