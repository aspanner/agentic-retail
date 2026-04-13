# Agentic Retail Demo

A multi-agent retail system where autonomous LLM-powered agents shop on behalf of customers — comparing offers across stores, checking upcoming sales, respecting personal preferences (dietary, style, budget), negotiating prices, and purchasing across categories from groceries to clothing.

## Quick Start

```bash
cd /home/redhat/git/agentic-retail

# Install dependencies
/usr/bin/python3.13 -m pip install --user -r requirements.txt

# Start the Streamlit app
/usr/bin/python3.13 -m streamlit run app.py --server.headless true

# Start the MLflow UI (separate terminal)
/usr/bin/python3.13 start_mlflow.py
```

- **App:** http://localhost:8501
- **MLflow:** http://localhost:5001

### Environment Setup

Create `config/.env` with the following keys:

```env
LLM_BASE_URL=https://litellm-prod.apps.maas.redhatworkshops.io/v1
QWEN3_API_KEY=sk-...
QWEN3_MODEL=qwen3-14b
DEEPSEEK_API_KEY=sk-...
DEEPSEEK_MODEL=deepseek-r1-distill-qwen-14b
LLAMA_SCOUT_API_KEY=sk-...
LLAMA_SCOUT_MODEL=llama-scout-17b
EMBEDDING_API_KEY=sk-...
EMBEDDING_MODEL=nomic-embed-text-v1-5
```

The app validates all required keys at startup and displays a clear error if any are missing.

### Running Tests

```bash
/usr/bin/python3.13 -m pytest tests/ -v
```

54 tests covering shop agent, metrics, negotiation engine, and settings validation.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     Streamlit Web UI                         │
│  ┌──────────┬──────────┬──────────┬──────────┬─────────────┐ │
│  │ Shopping │ Visual   │ Numbers  │ Autono-  │ Evaluation  │ │
│  │ Agent    │ Shopping │ Shopping │ mous Neg │ Harness     │ │
│  └────┬─────┴────┬─────┴────┬─────┴────┬─────┴──────┬──────┘ │
│       │          │          │          │            │        │
│  ┌────▼──────────▼──────────▼────┐ ┌───▼─────────────▼─────  │
│  │     Personal Agent (Buyer)    │ │    Negotiation Engine │ │
│  │  Qwen3 / DeepSeek / Llama    │ │   Buyer LLM ↔ Shop LLM│ │
│  │  Tool-calling loop            │ │   Multi-turn rounds   │ │
│  └────┬──────────────────────────┘ └───┬───────────────────┘ │
│       │  tool calls                    │  alternating turns  │
│  ┌────▼────────────────────────────────▼────────────────────┐│
│  │              Shop Agents (3 stores)                      ││
│  │  FreshMart · GreenGrocer · StyleHub                      ││
│  │  Semantic search (nomic embeddings) · quotes · promos    ││
│  │  Rules + LLM hybrid negotiation (DeepSeek)               ││
│  └────┬─────────────────────────────────────────────────────┘│
│       │                                                      │
│  ┌────▼─────────────────────────────────────────────────────┐│
│  │  Embedding Layer             JSON Data    MLflow (SQLite)││
│  │  nomic-embed-text-v1.5       stores/      mlflow.db      ││
│  │  768-dim, cosine sim         profiles/                   ││
│  └──────────────────────────────────────────────────────────┘│
└──────────────────────────────────────────────────────────────┘
```

Agents communicate via **direct Python function calls** within a single process. The personal agent's LLM decides which tools to call; the tool dispatcher calls shop agent methods directly. The autonomous negotiation engine alternates LLM calls between buyer and shop, passing each agent's output as the other's input. All LLM inference runs on a **shared Model-as-a-Service infrastructure** — the demo has no local GPU requirements; it sends API calls to centrally hosted models over the network.

**Semantic search:** Product catalogs are embedded at startup using `nomic-embed-text-v1.5` (768 dimensions) via the LiteLLM endpoint. Embeddings are computed once per store, cached across Streamlit reruns, and reused for every search. At query time, only the search string is embedded (one API call, ~50-100ms), then ranked by cosine similarity against the precomputed catalog vectors. Falls back to keyword search if embeddings are unavailable.

---

## Project Structure

```
agentic-retail/
├── app.py                          ← Streamlit entry point & sidebar
├── start_mlflow.py                 ← MLflow server launcher
├── requirements.txt                ← openai, python-dotenv, streamlit, mlflow, numpy, pytest
├── README.md                       ← Project README (AIOps research template)
├── AGENTIC_RETAIL_DEMO.md          ← this file (detailed documentation)
│
├── config/
│   ├── .env                        ← API keys and LLM endpoint (gitignored)
│   └── settings.py                 ← loads config, validates required keys, exports model names
│
├── agents/
│   ├── personal.py                 ← Personal shopping agent (LLM tool-calling loop)
│   ├── shop.py                     ← Shop agent (semantic search, catalog, rules/LLM negotiation)
│   ├── negotiation.py              ← Multi-turn autonomous negotiation engine
│   ├── scenarios.py                ← 5 predefined evaluation scenarios
│   └── metrics.py                  ← LLM call instrumentation, TTFT, cost calc
│
├── tabs/
│   ├── helpers.py                  ← Shared rendering, cart logic, product cards
│   ├── tab_shop.py                 ← Tab 1: conversational shopping agent
│   ├── tab_visual.py               ← Tab 2: visual product browsing
│   ├── tab_numbers.py              ← Tab 3: data-table shopping
│   ├── tab_negotiate.py            ← Tab 4: autonomous negotiation viewer
│   └── tab_eval.py                 ← Tab 5: evaluation harness with MLflow
│
├── tests/
│   ├── test_shop.py                ← ShopAgent: search, quotes, negotiation, orders, embeddings
│   ├── test_metrics.py             ← Cost computation, result analysis
│   ├── test_negotiation.py         ← Negotiation engine, JSON parsing, multi-turn scenarios
│   └── test_settings.py            ← Config validation
│
├── data/
│   ├── stores/
│   │   ├── freshmart.json          ← 26 items, 4 promos, competitive strategy
│   │   ├── greengrocer.json        ← 25 items, 5 promos, premium strategy
│   │   └── stylehub.json           ← 18 items, 4 promos, relationship strategy
│   └── profiles/
│       ├── alice.json              ← vegetarian, gluten-free, sustainability-focused
│       └── bob.json                ← classic style, higher budget, no restrictions
│
├── mlflow.db                       ← SQLite database for MLflow (gitignored)
└── .gitignore
```

---

## LLM Configuration

The agent brains run on a **shared Model-as-a-Service (MaaS) infrastructure** — the models are hosted centrally and accessed over the network via an OpenAI-compatible API. This means the demo itself doesn't need GPUs or local model weights; it sends inference requests to the shared MaaS platform the same way any application would call a cloud API. Multiple agents (buyer and shop) share the same infrastructure, each authenticated with their own API key.

The MaaS endpoint is a **LiteLLM proxy** running on OpenShift that routes requests to the appropriate model backend:

| Model | Role | Key |
|---|---|---|
| `qwen3-14b` | Buyer agent (tool calling, reasoning) | `QWEN3_API_KEY` |
| `deepseek-r1-distill-qwen-14b` | Shop negotiation, alternative buyer | `DEEPSEEK_API_KEY` |
| `llama-scout-17b` | Buyer/shop agent (multimodal capable) | `LLAMA_SCOUT_API_KEY` |
| `nomic-embed-text-v1-5` | Semantic search embeddings (768-dim) | `EMBEDDING_API_KEY` |

Endpoint: `https://litellm-prod.apps.maas.redhatworkshops.io/v1`

Any OpenAI-compatible endpoint can be used — swap the URL and keys to point at a local vLLM instance, RHEL AI, OpenShift AI, or any other provider.

---

## Semantic Search

Product search uses **pre-computed embeddings** instead of keyword matching. This enables natural-language queries that work even when search terms don't appear verbatim in the catalog.

**How it works:**
1. At startup, each store's catalog items are embedded via `nomic-embed-text-v1.5` through the LiteLLM endpoint (one batch API call per store)
2. Embeddings are L2-normalized and cached in memory as NumPy arrays
3. Streamlit's `@st.cache_resource` ensures embeddings are computed only once across reruns
4. At search time, the query string is embedded (single API call), then ranked by cosine similarity against the catalog vectors
5. Results above a configurable threshold (default 0.25) are returned, sorted by relevance

**What this enables:**

| Query | Keyword (old) | Semantic (new) |
|---|---|---|
| `"smoothie ingredients"` | No matches | Frozen berries, bananas, protein powder |
| `"something warm for winter"` | No matches | Outerwear, sweaters at StyleHub |
| `"GF pasta"` | No matches | Gluten-Free Penne Pasta |
| `"healthy snack"` | No matches | Yogurt, fruit, nuts |

Falls back to keyword search if the embedding endpoint is unavailable.

---

## The Five Tabs

### 1. Shopping Agent

Interactive chat with a personal shopping agent. The agent uses tool calling to search stores, check promotions, compare prices, and negotiate — all while respecting the customer's dietary restrictions, material preferences, budget, and sustainability priorities.

**Features:**
- Natural language shopping requests
- Agent reasoning visible in expandable panels
- Tool calls shown with arguments, results, and timing
- Customer profile and preferences in sidebar

### 2. Visual Shopping

Browse all 69 products across 3 stores as visual product cards with category icons, attribute badges (Organic, Local, Gluten-Free, Vegan, Sustainable), and sale price strikethroughs.

**Features:**
- Filters: categories, stores, max price, organic-only, on-sale-only
- Sort: price, name, margin %
- Cross-store price comparison bars for overlapping items
- Add to cart buttons on every card
- Cart summary in the filter panel

### 3. Numbers-based Shopping

Full data tables for analytically-minded shoppers. Same catalog, same cart, presented as sortable/filterable tables with full cost, margin, and promotion data.

**Features:**
- Editable quantity column — set qty and click "Add selected to cart"
- Catalog overview metrics (69 items, avg price, avg margin, on sale count)
- Cross-store price matrix with spread calculations
- Margin analysis by store and by category
- Promotions calendar with coupon codes
- Cart summary in the filter panel (same location as Visual tab)

### 4. Autonomous Negotiation

Watch two LLM agents negotiate price in real time. The buyer agent (representing the customer) and the shop agent (representing the retailer) go back and forth across multiple rounds until they reach a deal, one walks away, or the round limit is hit.

**Features:**
- Independent model selection for buyer and shop agents (qwen3-14b, deepseek-r1, llama-scout-17b)
- Negotiation strategy selector (competitive / premium / relationship)
- Configurable max rounds (2–10)
- Automatic competitor price detection from cross-store data
- Chat-style transcript showing each round with role, action, price, message
- Per-turn latency and model attribution
- System prompts viewable in expander
- Outcome metrics: original price, final price, shopper savings ($ and %), shop margin after deal
- Full logging to MLflow (see below)

**Negotiation strategies:**

| Strategy | Personality | Sweeteners |
|---|---|---|
| **Competitive** | Match aggressively, protect basket size | Free delivery, loyalty points, 5% off next order |
| **Premium** | Rarely discount, emphasize quality/provenance | Free sample, recipe card, reusable bag |
| **Relationship** | Bundle perks over price cuts | Free alterations, early access, 10% bundle discount |

### 5. Evaluation Harness

Automated evaluation of the shopping agent across predefined scenarios. Runs the buyer agent with instrumented LLM calls and collects comprehensive metrics.

**Features:**
- Independent model selection for buyer and shop agents
- Editable scenario prompts (inline with toggle checkboxes)
- Configurable token pricing ($/1M tokens) for cost calculation
- Per-scenario results: 8 metric cards, LLM call breakdown table, tool call log
- Shopping analysis: cross-store savings, negotiation results, shop margins per item
- Full logging to MLflow

**Predefined scenarios:**

| Scenario | Customer | What it tests |
|---|---|---|
| Weekly Grocery Run | Alice | Vegetarian/GF meal planning, cross-store comparison |
| Outfit for an Event | Bob | Clothing search, material filtering, sale awareness |
| Price Comparison | Alice | Almond milk cross-store, price-match negotiation |
| Sale Awareness | Alice | Quinoa/apple promotion detection, wait recommendation |
| Cross-Category Bundle | Bob | Running shoes + smoothie ingredients across stores |

---

## Shopping Cart & Checkout

Items can be added to the cart from the Visual tab (card buttons) or Numbers tab (editable qty column). The cart is shared across all tabs.

**Checkout flow:**

1. **Checkout** — the shopper's agent automatically scans each cart item for cheaper cross-store alternatives and triggers price-match negotiations
2. **Review** — results show per-item: original price, negotiated price, savings ($ and %), and the shop's response
3. **Negotiate more** — re-run negotiations for additional concessions; each round is logged in the Negotiation Log expander with prompts, responses, and outcomes
4. **Confirm order** — finalizes at the negotiated prices

---

## Shop Agent: Rules + LLM Hybrid

The shop agent handles most operations deterministically (semantic search, quotes, stock, promotions). Negotiation combines hard rules with LLM reasoning:

**Rules layer (always enforced):**
- Floor price = cost × 1.03 (never sell below 3% above cost)
- Cost derived from per-category margins in store JSON data
- Stock pressure: high stock (>100) makes the shop more aggressive
- If competitor price is already higher, no match needed

**LLM layer (DeepSeek-R1, when available):**
- Receives item details, cost, stock, floor constraint, and store personality
- Crafts a counter-offer within constraints
- Selects sweeteners from the store's available list
- Falls back to rules if LLM call fails

**Public API:** The shop agent exposes `get_item()`, `get_cost()`, `.items`, and `.category_margins` for external consumers (evaluation harness, metrics analysis).

Per-category margins vary by store (e.g., FreshMart produce: 40%, StyleHub outerwear: 60%).

---

## MLflow Integration

All evaluation and negotiation runs are logged to MLflow with a SQLite backend (`mlflow.db`).

**Two experiments:**

| Experiment | What's logged |
|---|---|
| `agentic-retail-eval` | Evaluation harness runs |
| `autonomous-negotiations` | Autonomous negotiation runs |

**Evaluation harness logs:**

| Category | Fields |
|---|---|
| Params | scenario, buyer_model, shop_model, strategy, customer, type |
| Metrics | wall_time_ms, tool_calls, buyer/shop LLM calls, prompt/completion tokens, token costs, avg TTFT, avg latency, buyer goods cost, shop goods margin/%, negotiation savings, total savings |
| Artifacts | `prompt.txt`, `agent_response.txt`, `agent_reasoning.txt` (thinking blocks), `conversation_history.json` (full message history), `tool_calls.json`, `llm_call_details.json` |

**Autonomous negotiation logs:**

| Category | Fields |
|---|---|
| Params | item, store, competitor, buyer/shop model, strategy, customer, max_rounds, **outcome**, **deal_reached** |
| Metrics | original/competitor/final price, discount ($ and %), margin_given_away, shop_margin_after_pct, deal_reached (0/1), rounds, total/buyer/shop LLM time |
| Artifacts | `negotiation_transcript.md` (full conversation with reasoning in collapsible sections), `negotiation_transcript.json` (structured, includes `raw_response` per turn), `buyer_system_prompt.txt`, `shop_system_prompt.txt`, `outcome_summary.txt` |

**Outcome values:** `buyer_accepted`, `shop_accepted`, `buyer_walked_away`, `shop_rejected`, `max_rounds`

---

## Instrumentation

LLM calls are instrumented via `agents/metrics.py`:

- **TTFT (Time to First Token)** — measured using streaming API; falls back to total latency if streaming unavailable
- **Total latency** — wall-clock time per LLM call
- **Token counts** — prompt and completion tokens from the API `usage` field
- **Cost** — computed from tokens × configurable per-million-token prices
- **Tool call timing** — wall-clock time for each tool execution

---

## Store Data

Three stores with realistic product catalogs:

| Store | Items | Focus | Strategy |
|---|---|---|---|
| **FreshMart** | 26 | General grocery, competitive pricing | Competitive — match aggressively |
| **GreenGrocer** | 25 | Organic, local, premium | Premium — rarely discount |
| **StyleHub** | 18 | Clothing, sustainable fashion | Relationship — perks over price cuts |

Each store JSON contains: items with prices/attributes/stock, per-category margins, negotiation strategy with personality and sweeteners, and promotion schedules.

Promotion dates are set relative to the current date so the demo always has a mix of active and upcoming sales.

**Cross-store items** (for price comparison): Almond Milk, Bananas, Quinoa, Olive Oil, Fuji Apples, Sourdough Bread, Tofu, Lentils, Chickpeas, Frozen Berries, Protein Powder.

---

## Customer Profiles

| Profile | Diet | Allergies | Style | Budget | Sensitivity |
|---|---|---|---|---|---|
| **Alice** | Vegetarian, GF | Tree nuts | Minimalist, Scandinavian | $120/wk grocery, $150/item clothing | High (0.7) |
| **Bob** | No restrictions | None | Classic, Smart-casual | $150/wk grocery, $250/item clothing | Low (0.4) |

---

## Testing

54 tests across 4 modules:

| Module | Tests | What's covered |
|---|---|---|
| `test_shop.py` | 30 | Init, public accessors, keyword search, semantic search (mocked embeddings), quotes, promotions, stock, rule-based negotiation, strategy switching, orders, item text generation, cross-store consistency |
| `test_metrics.py` | 8 | Cost computation, result analysis (empty, single-store, cross-store savings, negotiation savings) |
| `test_negotiation.py` | 7 | JSON parsing (plain, with thinking, with code fences, invalid), thinking extraction, multi-turn negotiation (buyer accepts, buyer walks away, system prompt contents) |
| `test_settings.py` | 2 | All keys present, missing keys reported |

Run with: `/usr/bin/python3.13 -m pytest tests/ -v`

---

## Dependencies

```
openai>=1.30          # OpenAI-compatible LLM client
python-dotenv>=1.0    # .env file loading
streamlit>=1.35       # Web UI
mlflow>=2.14          # Experiment tracking
numpy>=1.26           # Embedding vector operations
pytest>=8.0           # Test framework
```

No database, no message bus, no container orchestration. The entire demo runs as a single Python process with JSON files for data and SQLite for MLflow.
