"""Shop Agent — serves a single retailer's catalog, quotes, promotions, and
handles price-match negotiation.

Deterministic operations (search, stock, quote) are plain functions.
Negotiation combines hard rules (cost-based floor, stock awareness) with an
LLM call (DeepSeek-R1) that crafts the actual counter-offer within those
constraints.  Falls back to pure rules if no LLM client is available.

Catalog search uses pre-computed embeddings (nomic-embed-text-v1-5 via the
LiteLLM endpoint) for semantic similarity matching.
"""

import json
import re
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

from agents.metrics import timed_completion
from config.settings import EMBEDDING_API_KEY, EMBEDDING_MODEL, LLM_BASE_URL

NEGOTIATION_STRATEGIES = {
    "competitive": {
        "approach": "competitive",
        "personality": (
            "We're the neighborhood price leader. Match competitors "
            "aggressively to keep customers. Sacrifice margin on "
            "individual items to protect basket size."
        ),
        "sweeteners": [
            "free_delivery", "double_loyalty_points", "5pct_off_next_order",
        ],
    },
    "premium": {
        "approach": "premium",
        "personality": (
            "We rarely discount. Our products are organic, local, and "
            "ethically sourced — the price reflects the quality. "
            "Emphasize provenance and sustainability over price. "
            "Offer a free sample or recipe card as a gesture."
        ),
        "sweeteners": ["free_sample", "recipe_card", "reusable_bag"],
    },
    "relationship": {
        "approach": "relationship",
        "personality": (
            "We build long-term relationships. Rather than slashing "
            "prices, offer styling perks — free alterations, early "
            "access to new collections, or a bundle discount."
        ),
        "sweeteners": [
            "free_alterations", "early_access_next_collection",
            "10pct_bundle_discount", "free_styling_session",
        ],
    },
}


def _item_text(item: dict) -> str:
    """Build a searchable text representation of a catalog item."""
    parts = [
        item["name"],
        item.get("category", ""),
        item.get("brand", ""),
        item.get("description", ""),
    ]
    attrs = item.get("attributes", {})
    parts += [k.replace("_", " ") for k, v in attrs.items() if v is True]
    return " ".join(parts)


_embed_client: OpenAI | None = None


def _get_embed_client() -> OpenAI:
    global _embed_client
    if _embed_client is None:
        _embed_client = OpenAI(base_url=LLM_BASE_URL, api_key=EMBEDDING_API_KEY)
    return _embed_client


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a batch of texts via the remote embedding endpoint.

    Returns an (N, dim) float32 array with L2-normalised rows.
    """
    client = _get_embed_client()
    resp = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
        encoding_format="float",
    )
    vecs = np.array(
        [d.embedding for d in sorted(resp.data, key=lambda d: d.index)],
        dtype=np.float32,
    )
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


class ShopAgent:
    def __init__(self, data_path: str | Path, llm_client=None,
                 negotiation_model: str = "deepseek-r1-distill-qwen-14b",
                 collect_metrics: bool = False):
        with open(data_path) as f:
            self.data = json.load(f)

        self.store_id: str = self.data["store_id"]
        self.store_name: str = self.data["store_name"]
        self.description: str = self.data.get("description", "")
        self.categories: list[str] = self.data.get("categories", [])
        self._items: dict = {item["item_id"]: item for item in self.data["items"]}
        self._promotions: list[dict] = self.data.get("promotions", [])

        self._strategy: dict = self.data.get("negotiation_strategy", {})
        self._category_margins: dict = self.data.get("category_margins", {})
        self._llm = llm_client
        self._negotiation_model = negotiation_model

        self.collect_metrics = collect_metrics
        self.negotiation_metrics: list[dict] = []

        self._embeddings: np.ndarray | None = None

    def build_embeddings(self):
        """Pre-compute catalog embeddings (call once at startup)."""
        texts = [_item_text(item) for item in self.data["items"]]
        self._embeddings = embed_texts(texts)

    def set_negotiation_strategy(self, strategy_name: str):
        if strategy_name in NEGOTIATION_STRATEGIES:
            self._strategy = NEGOTIATION_STRATEGIES[strategy_name]

    def reset_metrics(self):
        self.negotiation_metrics.clear()

    # ------------------------------------------------------------------
    # Catalog search (semantic when embeddings are available)
    # ------------------------------------------------------------------
    def search(self, query: str, max_price: float | None = None,
               category: str | None = None, top_k: int = 10,
               threshold: float = 0.25) -> dict:
        if self._embeddings is not None:
            return self._semantic_search(query, max_price, category,
                                         top_k, threshold)
        return self._keyword_search(query, max_price, category)

    def _semantic_search(self, query: str, max_price: float | None,
                         category: str | None, top_k: int,
                         threshold: float) -> dict:
        q_emb = embed_texts([query])
        scores = (self._embeddings @ q_emb.T).flatten()
        ranked = sorted(enumerate(scores), key=lambda x: -x[1])
        results = []

        for idx, score in ranked:
            if score < threshold:
                break
            item = self.data["items"][idx]
            if max_price is not None and item["price"] > max_price:
                continue
            if category and item["category"].lower() != category.lower():
                continue

            entry = self._item_entry(item, relevance=round(float(score), 3))
            results.append(entry)
            if len(results) >= top_k:
                break

        return {"store": self.store_name, "query": query,
                "results": results, "total_found": len(results),
                "search_mode": "semantic"}

    def _keyword_search(self, query: str, max_price: float | None,
                        category: str | None) -> dict:
        terms = query.lower().split()
        results = []

        for item in self.data["items"]:
            haystack = " ".join([
                item["name"],
                item.get("category", ""),
                item.get("brand", ""),
                item.get("description", ""),
                " ".join(str(v) for v in item.get("attributes", {}).values()),
            ]).lower()

            if not any(t in haystack for t in terms):
                continue
            if max_price is not None and item["price"] > max_price:
                continue
            if category and item["category"].lower() != category.lower():
                continue

            results.append(self._item_entry(item))

        return {"store": self.store_name, "query": query,
                "results": results, "total_found": len(results),
                "search_mode": "keyword"}

    def _item_entry(self, item: dict, relevance: float | None = None) -> dict:
        entry = {
            "item_id": item["item_id"],
            "name": item["name"],
            "price": item["price"],
            "unit": item.get("unit", "each"),
            "category": item["category"],
            "brand": item.get("brand", ""),
            "in_stock": item.get("in_stock", True),
            "attributes": item.get("attributes", {}),
            "store": self.store_name,
        }
        if relevance is not None:
            entry["relevance"] = relevance
        promos = self._promos_for(item["item_id"])
        if promos:
            entry["promotions"] = promos
        return entry

    # ------------------------------------------------------------------
    # Price quote
    # ------------------------------------------------------------------
    def get_quote(self, item_id: str) -> dict:
        item = self._items.get(item_id)
        if not item:
            return {"error": f"Item {item_id} not found at {self.store_name}"}

        now = datetime.now()
        active, upcoming = None, None
        for p in self._promos_for(item_id):
            start = datetime.strptime(p["starts"], "%Y-%m-%d")
            end = datetime.strptime(p["ends"], "%Y-%m-%d") + timedelta(days=1)
            if start <= now < end:
                active = p
            elif start > now:
                upcoming = p

        quote: dict = {
            "item_id": item_id,
            "name": item["name"],
            "regular_price": item["price"],
            "current_price": active["sale_price"] if active else item["price"],
            "unit": item.get("unit", "each"),
            "in_stock": item.get("in_stock", True),
            "store": self.store_name,
        }
        if active:
            quote["active_promotion"] = {
                "sale_price": active["sale_price"],
                "ends": active["ends"],
                "coupon_code": active.get("coupon_code"),
            }
        if upcoming:
            quote["upcoming_promotion"] = {
                "sale_price": upcoming["sale_price"],
                "starts": upcoming["starts"],
                "ends": upcoming["ends"],
            }
        return quote

    # ------------------------------------------------------------------
    # Upcoming promotions
    # ------------------------------------------------------------------
    def get_promotions(self, category: str | None = None,
                       days_ahead: int = 7) -> dict:
        cutoff = datetime.now() + timedelta(days=days_ahead)
        now = datetime.now()
        results = []

        for p in self._promotions:
            start = datetime.strptime(p["starts"], "%Y-%m-%d")
            end = datetime.strptime(p["ends"], "%Y-%m-%d") + timedelta(days=1)
            if start > cutoff:
                continue
            item = self._items.get(p["item_id"])
            if not item:
                continue
            if category and item["category"].lower() != category.lower():
                continue

            results.append({
                "item_id": p["item_id"],
                "item_name": item["name"],
                "original_price": item["price"],
                "sale_price": p["sale_price"],
                "discount_pct": p.get("discount_pct"),
                "starts": p["starts"],
                "ends": p["ends"],
                "status": "active" if start <= now < end else "upcoming",
                "coupon_code": p.get("coupon_code"),
            })

        return {"store": self.store_name, "promotions": results,
                "total": len(results)}

    # ------------------------------------------------------------------
    # Stock check
    # ------------------------------------------------------------------
    def check_stock(self, item_id: str) -> dict:
        item = self._items.get(item_id)
        if not item:
            return {"error": f"Item {item_id} not found"}
        return {
            "item_id": item_id,
            "name": item["name"],
            "in_stock": item.get("in_stock", True),
            "quantity": item.get("stock_quantity", 0),
            "store": self.store_name,
        }

    # ------------------------------------------------------------------
    # Price-match negotiation (rules + LLM hybrid)
    # ------------------------------------------------------------------
    def negotiate_price(self, item_id: str, competitor_store: str,
                        competitor_price: float) -> dict:
        item = self._items.get(item_id)
        if not item:
            return {"error": f"Item {item_id} not found"}

        our_price = item["price"]
        cost = self._get_cost(item)
        stock = item.get("stock_quantity", 0)
        strategy = self._strategy.get("approach", "neutral")
        sweeteners = self._strategy.get("sweeteners", [])

        if competitor_price >= our_price:
            return {
                "response": "match_unnecessary",
                "message": (f"Our price of ${our_price:.2f} is already at or "
                            f"below ${competitor_price:.2f}."),
                "final_price": our_price,
                "store": self.store_name,
            }

        floor = round(cost * 1.03, 2)
        room = round(our_price - floor, 2)
        stock_pressure = "high" if stock > 100 else "low" if stock < 20 else "normal"

        constraints = {
            "our_price": our_price,
            "cost": cost,
            "floor_price": floor,
            "room_to_negotiate": room,
            "competitor_store": competitor_store,
            "competitor_price": competitor_price,
            "stock_level": stock,
            "stock_pressure": stock_pressure,
            "strategy": strategy,
            "sweeteners": sweeteners,
            "can_match": competitor_price >= floor,
        }

        if self._llm:
            llm_result = self._llm_negotiate(item, constraints)
            if llm_result:
                return llm_result

        return self._rule_negotiate(item, constraints)

    def _get_cost(self, item: dict) -> float:
        if "cost" in item:
            return item["cost"]
        category = item.get("category", "")
        margin = self._category_margins.get(category, 0.30)
        return round(item["price"] * (1 - margin), 2)

    def _rule_negotiate(self, item: dict, ctx: dict) -> dict:
        our_price = ctx["our_price"]
        competitor_price = ctx["competitor_price"]
        floor = ctx["floor_price"]
        competitor_store = ctx["competitor_store"]

        if ctx["can_match"]:
            if ctx["stock_pressure"] == "high":
                final = round(competitor_price * 0.97, 2)
            else:
                final = round(competitor_price - 0.10, 2)
            final = max(final, floor)
            return {
                "response": "matched",
                "message": (f"We'll beat {competitor_store}'s price! "
                            f"Your price: ${final:.2f}"),
                "original_price": our_price,
                "final_price": final,
                "savings": round(our_price - final, 2),
                "store": self.store_name,
                "negotiation_method": "rules",
            }

        sweetener = ctx["sweeteners"][0] if ctx["sweeteners"] else "free_delivery"
        return {
            "response": "counter_offer",
            "message": (f"We can't go as low as ${competitor_price:.2f}, but "
                        f"we can offer ${floor:.2f} plus {sweetener}."),
            "original_price": our_price,
            "counter_price": floor,
            "sweetener": sweetener,
            "store": self.store_name,
            "negotiation_method": "rules",
        }

    def _llm_negotiate(self, item: dict, ctx: dict) -> dict | None:
        personality = self._strategy.get("personality", "Be fair and professional.")

        prompt = f"""You are the pricing manager for {self.store_name}.
A customer's shopping agent is requesting a price match.

ITEM
  Name: {item["name"]}
  Category: {item["category"]}
  Our retail price: ${ctx["our_price"]:.2f}
  Our cost: ${ctx["cost"]:.2f}
  Stock on hand: {ctx["stock_level"]} units ({ctx["stock_pressure"]} pressure)

COMPETITOR
  Store: {ctx["competitor_store"]}
  Their price: ${ctx["competitor_price"]:.2f}

HARD CONSTRAINTS (you MUST obey these)
  Absolute floor price: ${ctx["floor_price"]:.2f} — never offer below this.
  Can we match their price? {"Yes" if ctx["can_match"] else "No, it is below our floor."}

STORE PERSONALITY
  {personality}

AVAILABLE SWEETENERS (pick at most two): {", ".join(ctx["sweeteners"])}

Respond with a short JSON object (no markdown fences):
{{"action": "match" or "counter" or "decline",
 "offered_price": <number at or above floor>,
 "sweeteners": [<list of sweeteners offered, if any>],
 "message": "<1-2 sentence response to the customer's agent>"}}"""

        try:
            if self.collect_metrics:
                msg, metric = timed_completion(
                    self._llm, model=self._negotiation_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7, max_tokens=300,
                )
                metric["role"] = "shop"
                self.negotiation_metrics.append(metric)
                raw = msg.content or ""
            else:
                resp = self._llm.chat.completions.create(
                    model=self._negotiation_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7, max_tokens=300,
                )
                raw = resp.choices[0].message.content or ""

            raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            raw = re.sub(r"```json\s*", "", raw)
            raw = re.sub(r"```\s*$", "", raw)
            decision = json.loads(raw)
        except Exception:
            return None

        offered = decision.get("offered_price", ctx["floor_price"])
        if offered < ctx["floor_price"]:
            offered = ctx["floor_price"]

        action = decision.get("action", "counter")
        sweetener_list = decision.get("sweeteners", [])
        message = decision.get("message", "")

        result: dict[str, Any] = {
            "response": "matched" if action == "match" else "counter_offer",
            "message": message,
            "original_price": ctx["our_price"],
            "store": self.store_name,
            "negotiation_method": "llm",
        }

        if action == "match":
            result["final_price"] = offered
            result["savings"] = round(ctx["our_price"] - offered, 2)
        else:
            result["counter_price"] = offered
        if sweetener_list:
            result["sweeteners"] = sweetener_list

        return result

    # ------------------------------------------------------------------
    # Place order (simulated)
    # ------------------------------------------------------------------
    def place_order(self, items: list[dict]) -> dict:
        order_lines = []
        total = 0.0

        for req in items:
            item = self._items.get(req["item_id"])
            if not item:
                order_lines.append({"item_id": req["item_id"],
                                    "error": "not found"})
                continue
            qty = req.get("quantity", 1)
            subtotal = round(item["price"] * qty, 2)
            total += subtotal
            order_lines.append({
                "item_id": item["item_id"],
                "name": item["name"],
                "quantity": qty,
                "unit_price": item["price"],
                "subtotal": subtotal,
            })

        return {
            "order_id": f"ORD-{uuid.uuid4().hex[:8].upper()}",
            "store": self.store_name,
            "items": order_lines,
            "total": round(total, 2),
            "status": "confirmed",
            "estimated_pickup": "Tomorrow 10:00 AM",
        }

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------
    def get_item(self, item_id: str) -> dict | None:
        return self._items.get(item_id)

    def get_cost(self, item: dict) -> float:
        return self._get_cost(item)

    @property
    def items(self) -> dict[str, dict]:
        return dict(self._items)

    @property
    def category_margins(self) -> dict[str, float]:
        return dict(self._category_margins)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _promos_for(self, item_id: str) -> list[dict]:
        return [p for p in self._promotions if p["item_id"] == item_id]
