# 🔬 Project Title: Agentic Retail — Multi-Agent Shopping with LLM Negotiation

> **Executive Summary:** An end-to-end agentic retail demo where autonomous LLM-powered shopping agents search, compare prices, negotiate with store agents, and purchase — all instrumented with MLflow for evaluation and cost analysis.

---

## 📌 Research Overview
* **Status:** `🏗️ In-Progress`
* **Domain:** Agentic AI Architectures, Multi-Agent Negotiation, Retail Automation
* **Core Question:** Can autonomous LLM agents effectively negotiate prices, compare across stores, and make purchasing decisions that respect complex customer preferences — and can we measure the cost/quality tradeoffs across models?

---

## 🎯 Desired Outcomes
* **Primary Objective:** To demonstrate that multi-agent LLM systems can autonomously handle real-world retail workflows (search, compare, negotiate, buy) while remaining measurable and cost-effective.
* **Key Deliverables:**
    - [x] **Personal Shopping Agent:** LLM agent with tool-calling that searches, compares, and purchases across multiple stores
    - [x] **Shop Negotiation Agent:** Hybrid rules + LLM agent that enforces business constraints while negotiating naturally
    - [x] **Autonomous Negotiation Engine:** Multi-turn buyer-vs-shop negotiation with configurable strategies
    - [x] **Semantic Search:** Embedding-based product search using nomic-embed-text-v1.5 via LiteLLM
    - [x] **Evaluation Harness:** Scenario-based testing with MLflow logging (latency, tokens, cost, margins, savings)
    - [x] **Visual Dashboard:** Streamlit UI with 5 interactive tabs for shopping, browsing, analysis, negotiation, and evaluation

---

## 🛠 Methodology & Framework

### Architecture

![Agentic Retail Architecture](architecture.png)

The system uses three cooperating agent types:

1. **PersonalAgent (Buyer)** — An LLM agent with tool-calling capabilities that acts on behalf of a customer. It searches stores, compares prices, checks promotions, requests price matches, and places orders — all while respecting dietary restrictions, allergies, material preferences, and budgets.

2. **ShopAgent (Seller)** — Each store has its own agent that serves catalog queries, quotes, and promotions deterministically, but uses an LLM for price-match negotiation within hard business constraints (cost floor, stock pressure, strategy).

3. **Negotiation Engine** — A multi-turn conversation between buyer and shop LLM agents, each with their own system prompt, strategy, and walk-away thresholds. Produces a full transcript with per-turn latency.

### Search

Product search uses **semantic embeddings** (nomic-embed-text-v1.5, 768 dimensions) computed once at startup via the LiteLLM endpoint. Queries are embedded at search time and ranked by cosine similarity, with keyword fallback.

### Negotiation Strategies

| Strategy | Personality | Sweeteners |
|---|---|---|
| **Competitive** | Price leader, match aggressively | Free delivery, loyalty points, 5% off next order |
| **Premium** | Quality-first, rarely discount | Free sample, recipe card, reusable bag |
| **Relationship** | Long-term value, perks over price | Free alterations, early access, bundle discount |

### Tech Stack
`Python 3.13`, `Streamlit`, `OpenAI SDK`, `MLflow`, `NumPy`, `LiteLLM (remote)`

### Models Used
- **qwen3-14b** — Buyer/shop agent (tool-calling, reasoning)
- **deepseek-r1-distill-qwen-14b** — Buyer/shop agent (chain-of-thought reasoning)
- **llama-scout-17b** — Buyer/shop agent (multimodal capable)
- **nomic-embed-text-v1.5** — Semantic search embeddings (768-dim)

---

## 📊 Data Management & Transparency
1. **Source:** Synthetic retail data — 3 stores (FreshMart, GreenGrocer, StyleHub) with ~25 items each, 2 customer profiles (Alice, Bob) with distinct preferences.
2. **Processing:** Store catalogs, promotions, and customer profiles are stored as JSON. Promotion dates are set relative to the current date to ensure demos always have active/upcoming sales.
3. **Ethical Considerations:** All data is synthetic. No real customer data is used. API keys are managed via `.env` files excluded from version control.

---

## 📂 Repository Structure
```text
├── agents/                 # Agent implementations
│   ├── personal.py         # PersonalAgent — buyer with tool calling
│   ├── shop.py             # ShopAgent — catalog, quotes, negotiation
│   ├── negotiation.py      # Autonomous multi-turn negotiation engine
│   ├── metrics.py          # LLM call instrumentation and analysis
│   └── scenarios.py        # Pre-defined evaluation scenarios
├── config/
│   ├── settings.py         # Environment config with startup validation
│   └── .env                # API keys (not committed)
├── data/
│   ├── profiles/           # Customer profiles (Alice, Bob)
│   └── stores/             # Store catalogs (FreshMart, GreenGrocer, StyleHub)
├── tabs/                   # Streamlit UI tab modules
│   ├── tab_shop.py         # Conversational shopping agent
│   ├── tab_visual.py       # Visual product browsing
│   ├── tab_numbers.py      # Data-table shopping with margin analysis
│   ├── tab_negotiate.py    # Autonomous negotiation viewer
│   ├── tab_eval.py         # Evaluation harness with MLflow
│   └── helpers.py          # Shared rendering and cart logic
├── tests/                  # Test suite (54 tests)
│   ├── test_shop.py        # ShopAgent tests
│   ├── test_metrics.py     # Metrics and analysis tests
│   ├── test_negotiation.py # Negotiation engine tests
│   └── test_settings.py    # Config validation tests
├── app.py                  # Streamlit entry point
├── start_mlflow.py         # MLflow server launcher
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API keys

Create `config/.env`:

```env
LLM_BASE_URL=https://<your model-as-a-backend-backend>/v1
QWEN3_API_KEY=your-key
DEEPSEEK_API_KEY=your-key
LLAMA_SCOUT_API_KEY=your-key
EMBEDDING_API_KEY=your-key
```

### 3. Start MLflow (optional, for experiment tracking)

```bash
python3.13 start_mlflow.py
```

MLflow UI: http://127.0.0.1:5001

### 4. Launch the app

```bash
python3.13 -m streamlit run app.py
```

App UI: http://localhost:8501

### 5. Run tests

```bash
python3.13 -m pytest tests/ -v
```

---

## 📈 What Gets Logged to MLflow

### Evaluation Harness (`agentic-retail-eval` experiment)
- Wall time, tool call count, LLM call breakdown (buyer vs shop)
- Token usage and cost per agent role
- TTFT (time to first token) and per-call latency
- Goods cost, shop margin, negotiation savings
- Full conversation history, agent reasoning, tool call details

### Autonomous Negotiation (`autonomous-negotiations` experiment)
- Original/final price, discount percentage, margin given away
- Deal outcome (accepted, rejected, walked away, max rounds)
- Per-round transcript with latency and reasoning
- Buyer and shop system prompts
- Round count, total/buyer/shop LLM time
