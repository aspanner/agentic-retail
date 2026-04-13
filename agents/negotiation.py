"""Autonomous multi-turn negotiation engine.

Two LLM agents — a buyer and a shop — negotiate the price of an item
across multiple rounds until they reach a deal, one walks away, or the
round limit is hit.
"""

import json
import re
import time
from typing import Any

from openai import OpenAI


MAX_ROUNDS = 6


def _extract_thinking(text: str) -> tuple[str, str]:
    """Return (thinking, cleaned_text) preserving both."""
    parts = re.findall(r"<think>(.*?)</think>", text, re.DOTALL)
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return "\n".join(p.strip() for p in parts), cleaned


def _parse_json(raw: str) -> dict:
    _, cleaned = _extract_thinking(raw)
    cleaned = re.sub(r"```json\s*", "", cleaned)
    cleaned = re.sub(r"```\s*$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {}


def run_negotiation(
    *,
    item: dict,
    store_name: str,
    store_strategy: dict,
    category_margins: dict,
    competitor_store: str,
    competitor_price: float,
    buyer_profile: dict,
    buyer_client: OpenAI,
    buyer_model: str,
    shop_client: OpenAI,
    shop_model: str,
    max_rounds: int = MAX_ROUNDS,
) -> dict[str, Any]:
    """Run a multi-turn negotiation and return the full transcript."""

    our_price = item["price"]
    category = item.get("category", "")
    margin = category_margins.get(category, 0.30)
    cost = item.get("cost", round(our_price * (1 - margin), 2))
    floor = round(cost * 1.03, 2)
    stock = item.get("stock_quantity", 0)
    stock_pressure = "high" if stock > 100 else "low" if stock < 20 else "normal"
    personality = store_strategy.get("personality", "Be fair and professional.")
    sweeteners = store_strategy.get("sweeteners", [])

    buyer_name = buyer_profile.get("name", "Customer")
    price_sens = buyer_profile.get("general", {}).get("price_sensitivity", 0.5)
    walk_away = round(competitor_price * (1 + 0.05 * (1 - price_sens)), 2)

    shop_system = f"""You are the pricing manager for {store_name}.
You are in a multi-turn price negotiation with a customer's shopping agent.

ITEM: {item["name"]} (category: {category})
YOUR RETAIL PRICE: ${our_price:.2f}
YOUR COST: ${cost:.2f}
ABSOLUTE FLOOR: ${floor:.2f} — never offer below this.
STOCK: {stock} units ({stock_pressure} pressure)
STORE PERSONALITY: {personality}
AVAILABLE SWEETENERS: {", ".join(sweeteners)}

The customer's agent will make offers or counter-offers. You must respond
with a JSON object (no markdown fences):
{{"action": "accept" or "counter" or "reject",
 "price": <your offered price, >= ${floor:.2f}>,
 "sweeteners": [<sweeteners you include, if any>],
 "message": "<1-2 sentence response to the buyer>"}}

Strategy tips:
- Start higher, concede gradually across rounds
- Use sweeteners instead of price cuts when near your floor
- Accept if the buyer's offer is above your floor
- Reject only if continuing is pointless"""

    buyer_system = f"""You are {buyer_name}'s personal shopping agent, negotiating the \
price of {item["name"]} at {store_name}.

CURRENT PRICE: ${our_price:.2f}
COMPETITOR ({competitor_store}): ${competitor_price:.2f}
YOUR WALK-AWAY PRICE: ${walk_away:.2f} — if the shop won't go below this, \
walk away and buy from the competitor.
PRICE SENSITIVITY: {price_sens:.1f}/1.0 (higher = more aggressive)

You are negotiating to get the best possible price. Respond with a JSON
object (no markdown fences):
{{"action": "offer" or "accept" or "walk_away",
 "price": <the price you are offering or accepting>,
 "message": "<1-2 sentence message to the shop>"}}

Strategy:
- Open with an aggressive offer near the competitor's price
- If the shop counters, push back but concede slightly each round
- Accept if their price is at or below your walk-away threshold
- Walk away if they won't come close after several rounds"""

    transcript: list[dict] = []
    buyer_history: list[dict] = [{"role": "system", "content": buyer_system}]
    shop_history: list[dict] = [{"role": "system", "content": shop_system}]

    outcome = "no_deal"
    final_price = our_price
    total_buyer_ms = 0.0
    total_shop_ms = 0.0
    t_start = time.monotonic()

    buyer_history.append({
        "role": "user",
        "content": (f"The shop is selling {item['name']} for ${our_price:.2f}. "
                    f"I can get it at {competitor_store} for ${competitor_price:.2f}. "
                    f"Start negotiating."),
    })

    for rnd in range(1, max_rounds + 1):
        # ── buyer's turn ─────────────────────────────────────────────
        t0 = time.monotonic()
        try:
            b_resp = buyer_client.chat.completions.create(
                model=buyer_model, messages=buyer_history,
                temperature=0.7, max_tokens=1024,
            )
            b_raw = b_resp.choices[0].message.content or ""
        except Exception as exc:
            b_raw = json.dumps({"action": "walk_away", "price": competitor_price,
                                "message": f"Error: {exc}"})
        buyer_ms = round((time.monotonic() - t0) * 1000, 1)
        total_buyer_ms += buyer_ms

        b_thinking, b_clean = _extract_thinking(b_raw)
        b_decision = _parse_json(b_raw)
        b_action = b_decision.get("action", "offer")
        b_price = b_decision.get("price", competitor_price)
        b_msg = b_decision.get("message", b_clean)

        transcript.append({
            "round": rnd, "agent": "buyer", "action": b_action,
            "price": b_price, "message": b_msg,
            "reasoning": b_thinking, "raw_response": b_raw,
            "latency_ms": buyer_ms,
        })

        buyer_history.append({"role": "assistant", "content": b_clean})

        if b_action == "accept":
            outcome = "buyer_accepted"
            final_price = b_price
            break
        if b_action == "walk_away":
            outcome = "buyer_walked_away"
            final_price = our_price
            break

        # ── shop's turn ──────────────────────────────────────────────
        shop_history.append({
            "role": "user",
            "content": f"Buyer's agent says: \"{b_msg}\" — offering ${b_price:.2f}",
        })

        t0 = time.monotonic()
        try:
            s_resp = shop_client.chat.completions.create(
                model=shop_model, messages=shop_history,
                temperature=0.7, max_tokens=1024,
            )
            s_raw = s_resp.choices[0].message.content or ""
        except Exception as exc:
            s_raw = json.dumps({"action": "reject", "price": our_price,
                                "message": f"Error: {exc}"})
        shop_ms = round((time.monotonic() - t0) * 1000, 1)
        total_shop_ms += shop_ms

        s_thinking, s_clean = _extract_thinking(s_raw)
        s_decision = _parse_json(s_raw)
        s_action = s_decision.get("action", "counter")
        s_price = max(s_decision.get("price", our_price), floor)
        s_msg = s_decision.get("message", s_clean)
        s_sweeteners = s_decision.get("sweeteners", [])

        transcript.append({
            "round": rnd, "agent": "shop", "action": s_action,
            "price": s_price, "message": s_msg,
            "reasoning": s_thinking, "raw_response": s_raw,
            "sweeteners": s_sweeteners, "latency_ms": shop_ms,
        })

        shop_history.append({"role": "assistant", "content": s_clean})

        if s_action == "accept":
            outcome = "shop_accepted"
            final_price = b_price
            break
        if s_action == "reject":
            outcome = "shop_rejected"
            final_price = our_price
            break

        buyer_history.append({
            "role": "user",
            "content": (f"Shop responds: \"{s_msg}\" — counter-offer "
                        f"${s_price:.2f}"
                        + (f" with {', '.join(s_sweeteners)}"
                           if s_sweeteners else "")),
        })

    else:
        outcome = "max_rounds"

    if outcome in ("buyer_accepted", "shop_accepted"):
        deal_reached = True
    elif outcome == "max_rounds":
        last_shop = [t for t in transcript if t["agent"] == "shop"]
        if last_shop:
            final_price = last_shop[-1]["price"]
        deal_reached = False
    else:
        deal_reached = False

    total_ms = round((time.monotonic() - t_start) * 1000, 1)
    discount = round(our_price - final_price, 2)
    discount_pct = round(discount / our_price * 100, 1) if our_price else 0
    margin_after = round((final_price - cost) / final_price * 100, 1) if final_price else 0

    return {
        "item": item["name"],
        "store": store_name,
        "competitor": competitor_store,
        "original_price": our_price,
        "competitor_price": competitor_price,
        "cost": cost,
        "floor": floor,
        "final_price": final_price,
        "outcome": outcome,
        "deal_reached": deal_reached,
        "rounds": len([t for t in transcript if t["agent"] == "buyer"]),
        "discount": discount,
        "discount_pct": discount_pct,
        "margin_given_away": discount,
        "shop_margin_after": margin_after,
        "transcript": transcript,
        "total_ms": total_ms,
        "buyer_ms": total_buyer_ms,
        "shop_ms": total_shop_ms,
        "buyer_model": buyer_model,
        "shop_model": shop_model,
        "buyer_system_prompt": buyer_system,
        "shop_system_prompt": shop_system,
    }
