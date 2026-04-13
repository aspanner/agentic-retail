"""Shared render helpers and cart logic used across all tabs."""

import json
from datetime import datetime

import streamlit as st


# ── Cart helpers ─────────────────────────────────────────────────────────

def init_cart():
    if "cart" not in st.session_state:
        st.session_state.cart = []


def add_to_cart(item: dict, qty: int = 1):
    cart = st.session_state.cart
    for c in cart:
        if c["item_id"] == item["item_id"] and c["store_id"] == item["store_id"]:
            c["qty"] += qty
            return
    price = item["price"]
    promo = item.get("promo")
    if promo:
        try:
            s = datetime.strptime(promo["starts"], "%Y-%m-%d")
            e = datetime.strptime(promo["ends"], "%Y-%m-%d")
            if s <= datetime.now() <= e:
                price = promo["sale_price"]
        except (KeyError, ValueError):
            pass
    cart.append({
        "item_id": item["item_id"], "store_id": item["store_id"],
        "name": item["name"], "store_name": item["store_name"],
        "price": price, "cost": item.get("cost", price * 0.65),
        "unit": item.get("unit", "each"), "qty": qty,
    })


def cart_total():
    return sum(c["price"] * c["qty"] for c in st.session_state.cart)


def cart_margin():
    return sum((c["price"] - c["cost"]) * c["qty"]
               for c in st.session_state.cart)


def render_cart_panel(key_prefix):
    """Render the cart summary inside a filter/side panel."""
    crt = st.session_state.cart
    if not crt:
        return
    st.divider()
    st.subheader(f"🛒 Your Cart ({sum(c['qty'] for c in crt)})")
    rows = [{
        "Item": c["name"], "Store": c["store_name"],
        "Qty": c["qty"], "Price": f"${c['price']:.2f}",
        "Subtotal": f"${c['price'] * c['qty']:.2f}",
    } for c in crt]
    st.dataframe(rows, width="stretch", hide_index=True)
    t = cart_total()
    m = cart_margin()
    st.metric("Cart Total", f"${t:.2f}")
    if t:
        st.caption(f"Shop margin: ${m:.2f} ({m / t * 100:.0f}%)")


# ── Render helpers ───────────────────────────────────────────────────────

def render_tool_calls(tool_calls):
    if not tool_calls:
        return
    with st.expander(f"🔧 Agent actions ({len(tool_calls)} tool calls)",
                     expanded=False):
        for tc in tool_calls:
            name, args, result = tc["tool"], tc["args"], tc["result"]
            args_s = ", ".join(f"{k}={json.dumps(v)}" for k, v in args.items())
            timing = f" ({tc['time_ms']}ms)" if "time_ms" in tc else ""
            st.markdown(
                f'<div class="tool-call-box">'
                f"<strong>{name}</strong>({args_s}){timing}</div>",
                unsafe_allow_html=True)
            _render_tool_result(result)


def _render_tool_result(result):
    cnt = result.get("total_found") or result.get("total")
    if cnt is not None:
        st.caption(f"↳ {cnt} results from {result.get('store', '?')}")
    elif "error" in result:
        st.error(result["error"])
    elif "order_id" in result:
        st.success(f"Order {result['order_id']} — ${result['total']:.2f}")
    elif "final_price" in result or "counter_price" in result:
        st.info(result.get("message", json.dumps(result)))
        extras = []
        if result.get("sweeteners"):
            extras.append("Sweeteners: " + ", ".join(result["sweeteners"]))
        meth = result.get("negotiation_method")
        if meth:
            extras.append(f"Decided by: {meth}")
        if extras:
            st.caption(" · ".join(extras))
    else:
        st.json(result)


def render_thinking(thinking):
    if not thinking:
        return
    with st.expander("💭 Agent reasoning", expanded=False):
        for block in thinking:
            st.markdown(f'<div class="thinking-box">{block}</div>',
                        unsafe_allow_html=True)


def metric_card(container, value, label):
    container.markdown(
        f'<div class="metric-card">'
        f'<div class="metric-val">{value}</div>'
        f'<div class="metric-lbl">{label}</div></div>',
        unsafe_allow_html=True)


def render_product_card(item, show_add=True, key_prefix=""):
    badges = []
    attrs = item.get("attributes", {})
    if attrs.get("organic"):
        badges.append('<span class="badge badge-organic">Organic</span>')
    if attrs.get("local"):
        badges.append('<span class="badge badge-local">Local</span>')
    if attrs.get("gluten_free"):
        badges.append('<span class="badge badge-gf">Gluten-Free</span>')
    if attrs.get("vegan"):
        badges.append('<span class="badge badge-vegan">Vegan</span>')
    if attrs.get("sustainable"):
        badges.append('<span class="badge badge-sustainable">Sustainable</span>')

    promo = item.get("promo")
    price_html = f'<span class="product-price price-current">${item["price"]:.2f}</span>'
    if promo:
        badges.append(f'<span class="badge badge-sale">-{promo.get("discount_pct", "")}%</span>')
        price_html = (
            f'<span class="product-price">'
            f'<span class="price-original">${item["price"]:.2f}</span> '
            f'<span class="price-sale">${promo["sale_price"]:.2f}</span>'
            f'</span>')

    cat_icons = {
        "produce": "🥬", "dairy": "🧀", "pantry": "🫙", "beverages": "🥤",
        "bakery": "🍞", "tops": "👕", "bottoms": "👖", "outerwear": "🧥",
        "shoes": "👟", "accessories": "🧣",
    }
    icon = cat_icons.get(item.get("category", ""), "📦")

    st.markdown(f"""
    <div class="product-card">
        <div style="font-size:2rem; margin-bottom:.3rem">{icon}</div>
        <div class="product-name">{item["name"]}</div>
        <div class="product-brand">{item.get("brand", "")} · {item["store_name"]}</div>
        {price_html}
        <div style="font-size:.75rem; color:#888">{item.get("unit", "each")}</div>
        <div style="margin-top:.4rem">{"".join(badges)}</div>
    </div>""", unsafe_allow_html=True)

    if show_add:
        key = f"{key_prefix}add_{item['store_id']}_{item['item_id']}"
        if st.button("Add to cart", key=key, type="secondary"):
            add_to_cart(item)
            st.rerun()


def render_comparison_visual(items, group_name):
    if not items:
        return
    prices = [i["price"] for i in items]
    min_p, max_p = min(prices), max(prices)

    st.markdown(f"**{group_name}**")
    for item in sorted(items, key=lambda x: x["price"]):
        savings_pct = ((max_p - item["price"]) / max_p * 100) if max_p > 0 else 0
        bar_width = max(8, savings_pct)
        color = "#059669" if item["price"] == min_p and len(items) > 1 else "#475569"
        label = f"${item['price']:.2f} — {item['store_name']}"
        if item["price"] == min_p and len(items) > 1:
            label += f"  (save ${max_p - item['price']:.2f})"
        st.markdown(f"""
        <div class="savings-bar">
            <div class="savings-fill" style="width:{bar_width}%;background:{color}">
                {label}
            </div>
        </div>""", unsafe_allow_html=True)
