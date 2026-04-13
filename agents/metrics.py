"""LLM call instrumentation — streaming wrapper for TTFT, latency, and token
measurement, plus cost and shopping-outcome analysis helpers."""

import time
import types
from typing import Any


# ── Instrumented LLM call ────────────────────────────────────────────────

def timed_completion(client, **kwargs) -> tuple[Any, dict]:
    """Run a chat completion, measuring TTFT, total latency, and token usage.

    Tries streaming first (for real TTFT), falls back to sync if the server
    doesn't support it.  Returns ``(message, metrics_dict)``.
    """
    try:
        return _stream_completion(client, **kwargs)
    except Exception:
        return _sync_completion(client, **kwargs)


def _stream_completion(client, **kwargs):
    model = kwargs.get("model", "unknown")
    kwargs["stream"] = True
    kwargs.setdefault("stream_options", {"include_usage": True})

    t0 = time.monotonic()
    stream = client.chat.completions.create(**kwargs)

    content_parts: list[str] = []
    tc_acc: dict[int, dict] = {}
    t_first: float | None = None
    usage = None

    for chunk in stream:
        if hasattr(chunk, "usage") and chunk.usage:
            usage = chunk.usage
        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta

        if t_first is None:
            if getattr(delta, "content", None) or getattr(delta, "tool_calls", None):
                t_first = time.monotonic()

        if getattr(delta, "content", None):
            content_parts.append(delta.content)

        if getattr(delta, "tool_calls", None):
            for tc in delta.tool_calls:
                idx = tc.index
                if idx not in tc_acc:
                    tc_acc[idx] = {"id": "", "name": "", "arguments": ""}
                if tc.id:
                    tc_acc[idx]["id"] = tc.id
                if tc.function:
                    if tc.function.name:
                        tc_acc[idx]["name"] = tc.function.name
                    if tc.function.arguments:
                        tc_acc[idx]["arguments"] += tc.function.arguments

    t_end = time.monotonic()

    content = "".join(content_parts) if content_parts else None
    tool_calls = None
    if tc_acc:
        tool_calls = [
            types.SimpleNamespace(
                id=tc_acc[i]["id"],
                function=types.SimpleNamespace(
                    name=tc_acc[i]["name"],
                    arguments=tc_acc[i]["arguments"],
                ),
                type="function",
            )
            for i in sorted(tc_acc)
        ]

    msg = types.SimpleNamespace(role="assistant", content=content,
                                tool_calls=tool_calls)

    metrics = {
        "model": model,
        "ttft_ms": round((t_first - t0) * 1000, 1) if t_first else None,
        "total_ms": round((t_end - t0) * 1000, 1),
        "prompt_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
        "completion_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
    }
    return msg, metrics


def _sync_completion(client, **kwargs):
    kwargs.pop("stream", None)
    kwargs.pop("stream_options", None)
    model = kwargs.get("model", "unknown")

    t0 = time.monotonic()
    resp = client.chat.completions.create(**kwargs)
    t_end = time.monotonic()

    msg = resp.choices[0].message
    usage = resp.usage

    metrics = {
        "model": model,
        "ttft_ms": None,
        "total_ms": round((t_end - t0) * 1000, 1),
        "prompt_tokens": getattr(usage, "prompt_tokens", 0) if usage else 0,
        "completion_tokens": getattr(usage, "completion_tokens", 0) if usage else 0,
    }
    return msg, metrics


# ── Cost helpers ─────────────────────────────────────────────────────────

def compute_cost(prompt_tokens: int, completion_tokens: int,
                 input_cost_per_m: float, output_cost_per_m: float) -> float:
    """Dollar cost from token counts and per-million-token prices."""
    return (prompt_tokens * input_cost_per_m / 1_000_000
            + completion_tokens * output_cost_per_m / 1_000_000)


# ── Shopping-outcome analysis ────────────────────────────────────────────

def analyze_results(tool_calls: list[dict], shops: dict) -> dict:
    """Derive savings, margins, and shopping stats from tool-call results."""
    stores_queried: set[str] = set()
    items_found = 0
    price_map: dict[str, list[dict]] = {}
    negotiations: list[dict] = []
    orders: list[dict] = []
    margin_rows: list[dict] = []
    seen_items: set[tuple[str, str]] = set()

    for tc in tool_calls:
        tool = tc["tool"]
        args = tc.get("args", {})
        result = tc.get("result", {})

        if tool == "search_store":
            store_id = args.get("store_id", "")
            stores_queried.add(store_id)
            for item in result.get("results", []):
                items_found += 1
                name_key = item["name"]
                price_map.setdefault(name_key, []).append({
                    "store": item.get("store", ""),
                    "store_id": store_id,
                    "price": item["price"],
                    "item_id": item["item_id"],
                })
                key = (store_id, item["item_id"])
                if key not in seen_items:
                    seen_items.add(key)
                    shop = shops.get(store_id)
                    if shop:
                        item_data = shop.get_item(item["item_id"])
                        if item_data:
                            cost = shop.get_cost(item_data)
                            price = item["price"]
                            margin_rows.append({
                                "Item": item["name"],
                                "Store": item.get("store", shop.store_name),
                                "Cost": round(cost, 2),
                                "Price": price,
                                "Margin %": round((price - cost) / price * 100, 1) if price else 0,
                            })

        elif tool == "request_price_match" and "error" not in result:
            negotiations.append(result)

        elif tool == "place_order" and "error" not in result:
            orders.append(result)

    cross_savings = []
    for name, entries in price_map.items():
        if len(entries) < 2:
            continue
        entries.sort(key=lambda e: e["price"])
        diff = entries[-1]["price"] - entries[0]["price"]
        if diff > 0.01:
            cross_savings.append({
                "Item": name,
                "Best Store": entries[0]["store"],
                "Best Price": entries[0]["price"],
                "Worst Price": entries[-1]["price"],
                "Saving": round(diff, 2),
            })

    neg_savings = sum(n.get("savings", 0) for n in negotiations)

    return {
        "stores_queried": len(stores_queried),
        "stores_list": sorted(stores_queried),
        "items_found": items_found,
        "cross_store_savings": cross_savings,
        "total_cross_savings": round(sum(s["Saving"] for s in cross_savings), 2),
        "negotiation_savings": round(neg_savings, 2),
        "total_savings": round(sum(s["Saving"] for s in cross_savings) + neg_savings, 2),
        "negotiations": negotiations,
        "orders": orders,
        "margins": margin_rows,
    }
