# Agentic Retail Demo

A multi-agent retail system where autonomous LLM-powered agents shop on behalf of customers — comparing offers across stores, checking upcoming sales, respecting personal preferences (dietary, style, budget), negotiating prices, and purchasing across categories from groceries to clothing.

## Quick Start

```bash
cd /home/redhat/git/retail

# Install dependencies
/usr/bin/python3.13 -m pip install --user -r requirements.txt

# Start the Streamlit app
/usr/bin/python3.13 -m streamlit run app.py --server.port 8501 --server.headless true

# Start the MLflow UI (separate terminal)
/usr/bin/python3.13 start_mlflow.py
```

- **App:** http://localhost:8501
- **MLflow:** http://localhost:5001

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     Streamlit Web UI                          │
│  ┌──────────┬──────────┬──────────┬──────────┬─────────────┐ │
│  │ Shopping │ Visual   │ Numbers  │ Autono-  │ Evaluation  │ │
│  │ Agent    │ Shopping │ Shopping │ mous Neg │ Harness     │ │
│  └────┬─────┴────┬─────┴────┬─────┴────┬─────┴──────┬──────┘ │
│       │          │          │          │             │        │
│  ┌────▼──────────▼──────────▼────┐ ┌───▼─────────────▼─────┐ │
│  │     Personal Agent (Buyer)    │ │    Negotiation Engine  │ │
│  │  Qwen3-14B / DeepSeek-R1     │ │   Buyer LLM ↔ Shop LLM│ │
│  │  Tool-calling loop            │ │   Multi-turn rounds    │ │
│  └────┬──────────────────────────┘ └───┬────────────────────┘ │
│       │  tool calls                    │  alternating turns   │
│  ┌────▼────────────────────────────────▼────────────────────┐ │
│  │              Shop Agents (3 stores)                      │ │
│  │  FreshMart · GreenGrocer · StyleHub                      │ │
│  │  Catalog search, quotes, promos, stock, negotiation      │ │
│  │  Rules + LLM hybrid (DeepSeek for negotiation)           │ │
│  └──────────────────────────────────────────────────────────┘ │
│       │                                                      │
│  ┌────▼──────────────────────────────────────────────────────┐│
│  │  JSON Data Layer                    MLflow (SQLite)       ││
│  │  stores/*.json  profiles/*.json     mlflow.db             ││
│  └───────────────────────────────────────────────────────────┘│
└──────────────────────────────────────────────────────────────┘
```

Agents communicate via **direct Python function calls** within a single process. The personal agent's LLM decides which tools to call; the tool dispatcher calls shop agent methods directly. The autonomous negotiation engine alternates LLM calls between buyer and shop, passing each agent's output as the other's input. All LLM inference runs on a **shared Model-as-a-Service infrastructure** — the demo has no local GPU requirements; it sends API calls to centrally hosted models over the network.

---

## Project Structure

```
retail/
├── app.py                          ← Streamlit UI (5 tabs, ~1350 lines)
├── start_mlflow.py                 ← MLflow server launcher
├── requirements.txt                ← openai, python-dotenv, streamlit, mlflow
├── AGENTIC_RETAIL_DEMO.md          ← this file
│
├── config/
│   ├── .env                        ← API keys and LLM endpoint (gitignored)
│   └── settings.py                 ← loads config, exports model names/keys
│
├── agents/
│   ├── personal.py                 ← Personal shopping agent (LLM tool-calling loop)
│   ├── shop.py                     ← Shop agent (catalog + rules/LLM negotiation)
│   ├── negotiation.py              ← Multi-turn autonomous negotiation engine
│   ├── scenarios.py                ← 5 predefined evaluation scenarios
│   └── metrics.py                  ← LLM call instrumentation, TTFT, cost calc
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

Endpoint: `https://litellm-prod.apps.maas.redhatworkshops.io/v1`

Configuration is in `config/.env`:

```
LLM_BASE_URL=https://litellm-prod.apps.maas.redhatworkshops.io/v1
QWEN3_API_KEY=sk-...
QWEN3_MODEL=qwen3-14b
DEEPSEEK_API_KEY=sk-...
DEEPSEEK_MODEL=deepseek-r1-distill-qwen-14b
```

Any OpenAI-compatible endpoint can be used — swap the URL and keys to point at a local vLLM instance, RHEL AI, OpenShift AI, or any other provider.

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
- Independent model selection for buyer and shop agents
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

The shop agent handles most operations deterministically (search, quotes, stock, promotions). Negotiation combines hard rules with LLM reasoning:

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

**Cross-store items** (for price comparison): Almond Milk, Bananas, Quinoa, Olive Oil, Fuji Apples, Sourdough Bread, Tofu, Lentils, Chickpeas, Frozen Berries, Protein Powder.

---

## Customer Profiles

| Profile | Diet | Allergies | Style | Budget | Sensitivity |
|---|---|---|---|---|---|
| **Alice** | Vegetarian, GF | Tree nuts | Minimalist, Scandinavian | $120/wk grocery, $150/item clothing | High (0.7) |
| **Bob** | No restrictions | None | Classic, Smart-casual | $150/wk grocery, $250/item clothing | Low (0.4) |

---

## Dependencies

```
openai>=1.30          # OpenAI-compatible LLM client
python-dotenv>=1.0    # .env file loading
streamlit>=1.35       # Web UI
mlflow>=2.14          # Experiment tracking
```

No database, no message bus, no container orchestration. The entire demo runs as a single Python process with JSON files for data and SQLite for MLflow.
