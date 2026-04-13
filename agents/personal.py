"""Personal Shopping Agent — LLM-driven agent that shops on behalf of a
customer, using tool calls to search stores, compare prices, check
promotions, and place orders while respecting the customer's preferences.
"""

import json
import re
import time
from typing import Any

from openai import OpenAI

from agents.metrics import timed_completion
from config.settings import LLM_BASE_URL, MODELS

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_store",
            "description": (
                "Search a store's catalog for products. Returns matching items "
                "with prices, attributes, and any active/upcoming promotions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "store_id": {
                        "type": "string",
                        "description": "Store to search",
                        "enum": ["freshmart", "greengrocer", "stylehub"],
                    },
                    "query": {
                        "type": "string",
                        "description": "Search terms (e.g. 'organic apples', 'wool sweater')",
                    },
                    "max_price": {
                        "type": "number",
                        "description": "Maximum price filter (optional)",
                    },
                    "category": {
                        "type": "string",
                        "description": "Category filter (optional)",
                    },
                },
                "required": ["store_id", "query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_upcoming_sales",
            "description": (
                "Check upcoming promotions and sales at a store. "
                "Shows items going on sale soon with discount details."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "store_id": {
                        "type": "string",
                        "enum": ["freshmart", "greengrocer", "stylehub"],
                    },
                    "category": {
                        "type": "string",
                        "description": "Filter by product category (optional)",
                    },
                    "days_ahead": {
                        "type": "integer",
                        "description": "How many days ahead to look (default 7)",
                    },
                },
                "required": ["store_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_price_quote",
            "description": (
                "Get current price, active discounts, and any upcoming "
                "promotions for a specific item at a store."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "store_id": {
                        "type": "string",
                        "enum": ["freshmart", "greengrocer", "stylehub"],
                    },
                    "item_id": {
                        "type": "string",
                        "description": "The item ID to quote",
                    },
                },
                "required": ["store_id", "item_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_price_match",
            "description": (
                "Ask a store to match or beat a competitor's lower price. "
                "The store may match, counter-offer, or decline."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "store_id": {
                        "type": "string",
                        "enum": ["freshmart", "greengrocer", "stylehub"],
                    },
                    "item_id": {"type": "string"},
                    "competitor_store": {"type": "string"},
                    "competitor_price": {"type": "number"},
                },
                "required": [
                    "store_id", "item_id",
                    "competitor_store", "competitor_price",
                ],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "place_order",
            "description": (
                "Place an order at a store. Only call this after the customer "
                "has approved the purchase."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "store_id": {
                        "type": "string",
                        "enum": ["freshmart", "greengrocer", "stylehub"],
                    },
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "item_id": {"type": "string"},
                                "quantity": {"type": "integer"},
                            },
                            "required": ["item_id", "quantity"],
                        },
                    },
                },
                "required": ["store_id", "items"],
            },
        },
    },
]

MAX_TOOL_ROUNDS = 10


def _strip_thinking(text: str) -> tuple[str, str]:
    """Separate <think>…</think> blocks from visible response content."""
    thinking_parts = re.findall(r"<think>(.*?)</think>", text, re.DOTALL)
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return "\n".join(t.strip() for t in thinking_parts), cleaned


def _build_system_prompt(profile: dict) -> str:
    name = profile["name"]
    grocery = profile.get("groceries", {})
    clothing = profile.get("clothing", {})
    general = profile.get("general", {})

    dietary = ", ".join(grocery.get("dietary", [])) or "none"
    allergies = ", ".join(grocery.get("allergies", [])) or "none"
    avoid_mat = ", ".join(clothing.get("avoid_materials", [])) or "none"
    fav_brands = ", ".join(clothing.get("favorite_brands", [])) or "none"
    styles = ", ".join(clothing.get("style", [])) or "any"
    wait_days = general.get("willing_to_wait_days", 7)

    return f"""You are {name}'s personal shopping agent. Help them find the \
best products across multiple stores while strictly respecting their \
preferences.

CUSTOMER PREFERENCES
  Dietary: {dietary}
  Allergies: {allergies}
  Organic preference: {grocery.get("organic_preference", "none")}
  Grocery budget: ${grocery.get("weekly_budget", "N/A")}/week
  Clothing sizes: top {clothing.get("sizes", {}).get("top", "?")}, \
bottom {clothing.get("sizes", {}).get("bottom", "?")}, \
shoes {clothing.get("sizes", {}).get("shoes", "?")}
  Clothing style: {styles}
  Avoid materials: {avoid_mat}
  Favorite brands: {fav_brands}
  Per-item budget: ${clothing.get("budget_per_item", "N/A")}
  Sustainability: {general.get("sustainability_priority", "medium")}
  Willing to wait for sales: {wait_days} days

AVAILABLE STORES
  freshmart  — General grocery, competitive prices
  greengrocer — Organic & local produce, premium pricing
  stylehub   — Clothing & fashion, curated sustainable brands

INSTRUCTIONS
1. Search relevant stores for what the customer needs.
2. ALWAYS check upcoming sales before recommending a purchase.
3. Compare prices across stores and present a clear recommendation.
4. Never recommend items that violate dietary restrictions, allergies, or \
avoided materials.
5. If an item goes on sale within {wait_days} days, suggest waiting.
6. Always present options and ask before placing an order.
7. Be concise. Show prices. Explain your reasoning briefly."""


class PersonalAgent:
    def __init__(self, profile: dict, shops: dict, model: str,
                 collect_metrics: bool = False):
        api_key = MODELS.get(model, "")
        self.client = OpenAI(base_url=LLM_BASE_URL, api_key=api_key)
        self.model = model
        self.profile = profile
        self.shops = shops
        self.system_prompt = _build_system_prompt(profile)
        self.history: list[dict] = []

        self.collect_metrics = collect_metrics
        self.call_metrics: list[dict] = []

    def reset(self):
        self.history.clear()
        self.call_metrics.clear()

    # ------------------------------------------------------------------
    # Main chat loop with tool calling
    # ------------------------------------------------------------------
    def chat(self, user_message: str) -> dict[str, Any]:
        self.history.append({"role": "user", "content": user_message})

        all_tool_calls: list[dict] = []
        all_thinking: list[str] = []
        t_interaction_start = time.monotonic()

        for _ in range(MAX_TOOL_ROUNDS):
            messages = [{"role": "system",
                         "content": self.system_prompt}] + self.history

            msg, call_metric = self._call_llm(messages)

            if call_metric:
                self.call_metrics.append(call_metric)

            content_raw = msg.content or ""
            thinking, content = _strip_thinking(content_raw)
            if thinking:
                all_thinking.append(thinking)

            if msg.tool_calls:
                self.history.append(_msg_to_dict(msg))

                for tc in msg.tool_calls:
                    try:
                        args = json.loads(tc.function.arguments)
                    except json.JSONDecodeError:
                        args = {}

                    t_tool = time.monotonic()
                    result = self._exec_tool(tc.function.name, args)
                    tool_ms = round((time.monotonic() - t_tool) * 1000, 1)

                    all_tool_calls.append({
                        "tool": tc.function.name,
                        "args": args,
                        "result": result,
                        "time_ms": tool_ms,
                    })
                    self.history.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, default=str),
                    })
            else:
                self.history.append({"role": "assistant", "content": content})
                total_ms = round((time.monotonic() - t_interaction_start) * 1000, 1)
                return {
                    "role": "assistant",
                    "content": content,
                    "thinking": all_thinking,
                    "tool_calls": all_tool_calls,
                    "interaction_time_ms": total_ms,
                }

        fallback = "I've done several rounds of research. Let me summarise what I found so far."
        self.history.append({"role": "assistant", "content": fallback})
        total_ms = round((time.monotonic() - t_interaction_start) * 1000, 1)
        return {
            "role": "assistant", "content": fallback,
            "thinking": all_thinking, "tool_calls": all_tool_calls,
            "interaction_time_ms": total_ms,
        }

    # ------------------------------------------------------------------
    # LLM call — instrumented or plain
    # ------------------------------------------------------------------
    def _call_llm(self, messages: list[dict]) -> tuple[Any, dict | None]:
        if self.collect_metrics:
            msg, metric = timed_completion(
                self.client,
                model=self.model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
            metric["role"] = "buyer"
            return msg, metric

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
        except Exception as exc:
            error_msg = f"LLM call failed: {exc}"
            import types
            return types.SimpleNamespace(
                role="assistant", content=error_msg, tool_calls=None,
            ), None

        return resp.choices[0].message, None

    # ------------------------------------------------------------------
    # Tool dispatcher
    # ------------------------------------------------------------------
    def _exec_tool(self, name: str, args: dict) -> dict:
        store_id = args.get("store_id", "")
        shop = self.shops.get(store_id)

        if name in ("search_store", "get_upcoming_sales", "get_price_quote",
                     "request_price_match", "place_order") and not shop:
            return {"error": f"Unknown store: {store_id}"}

        if name == "search_store":
            return shop.search(args["query"],
                               args.get("max_price"),
                               args.get("category"))
        if name == "get_upcoming_sales":
            return shop.get_promotions(args.get("category"),
                                       args.get("days_ahead", 7))
        if name == "get_price_quote":
            return shop.get_quote(args["item_id"])
        if name == "request_price_match":
            return shop.negotiate_price(args["item_id"],
                                        args["competitor_store"],
                                        args["competitor_price"])
        if name == "place_order":
            return shop.place_order(args["items"])

        return {"error": f"Unknown tool: {name}"}


def _msg_to_dict(msg) -> dict:
    """Convert a ChatCompletionMessage to a plain dict for history storage."""
    d: dict[str, Any] = {"role": msg.role}
    if msg.content:
        d["content"] = msg.content
    if msg.tool_calls:
        d["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in msg.tool_calls
        ]
    return d
