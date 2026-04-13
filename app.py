"""Agentic Retail Demo — Streamlit Web UI

Run with:  /usr/bin/python3.13 -m streamlit run app.py
"""

import json
import sys
from pathlib import Path

import mlflow
import streamlit as st
from openai import OpenAI

from agents.shop import NEGOTIATION_STRATEGIES, ShopAgent
from config.settings import (
    DEEPSEEK_API_KEY, DEEPSEEK_MODEL, LLM_BASE_URL, MODELS,
    QWEN3_API_KEY, QWEN3_MODEL,
    LLAMA_SCOUT_API_KEY, LLAMA_SCOUT_MODEL,
    check_settings,
)
from tabs.helpers import add_to_cart, cart_margin, cart_total, init_cart
from tabs import (
    render_shop, render_visual, render_numbers, render_negotiate, render_eval,
)

ROOT = Path(__file__).parent
DATA = ROOT / "data"

STORE_FILES = {
    "freshmart": DATA / "stores" / "freshmart.json",
    "greengrocer": DATA / "stores" / "greengrocer.json",
    "stylehub": DATA / "stores" / "stylehub.json",
}
PROFILE_DIR = DATA / "profiles"
MODEL_LIST = [QWEN3_MODEL, DEEPSEEK_MODEL, LLAMA_SCOUT_MODEL]

# ── Page config ──────────────────────────────────────────────────────────

st.set_page_config(page_title="Agentic Retail Demo", page_icon="🛒",
                   layout="wide", initial_sidebar_state="expanded")

# ── Startup checks ───────────────────────────────────────────────────────

missing = check_settings()
if missing:
    st.error(
        f"**Missing required environment variables:** {', '.join(missing)}\n\n"
        "Create a `config/.env` file (or export them) with:\n"
        "```\n"
        + "\n".join(f"{k}=your-key-here" for k in missing)
        + "\n```"
    )
    st.stop()

# ── MLflow ───────────────────────────────────────────────────────────────

mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
mlflow.set_experiment("agentic-retail-eval")

# ── Custom CSS ───────────────────────────────────────────────────────────

st.markdown("""
<style>
[data-testid="stSidebar"] { min-width: 320px; max-width: 400px; }
.tool-call-box {
    background: #1a1a2e; border-left: 3px solid #e94560;
    border-radius: 4px; padding: .6rem .8rem; margin: .3rem 0;
    font-size: .82rem; font-family: monospace; color: #c9c9c9;
}
.thinking-box {
    background: #1a1a2e; border-left: 3px solid #0f3460;
    border-radius: 4px; padding: .6rem .8rem; margin: .3rem 0;
    font-size: .82rem; color: #8888aa; font-style: italic;
}
.store-tag {
    display: inline-block; padding: 2px 8px; border-radius: 10px;
    font-size: .75rem; font-weight: 600; margin-right: 4px;
}
.store-freshmart  { background: #234d20; color: #a8e6a1; }
.store-greengrocer { background: #1b4332; color: #95d5b2; }
.store-stylehub   { background: #3d1f56; color: #d3b0f7; }
.metric-card {
    background: #0e1117; border: 1px solid #262730;
    border-radius: 8px; padding: 1rem; text-align: center;
}
.metric-val { font-size: 1.5rem; font-weight: 700; color: #fafafa; }
.metric-lbl { font-size: .75rem; color: #888; }
.product-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid #262730; border-radius: 12px;
    padding: 1.2rem; margin: .5rem 0; transition: transform .15s;
}
.product-card:hover { transform: translateY(-2px); }
.product-name { font-size: 1.05rem; font-weight: 600; color: #fafafa; margin-bottom: .3rem; }
.product-brand { font-size: .78rem; color: #888; }
.product-price { font-size: 1.4rem; font-weight: 700; margin: .5rem 0; }
.price-current { color: #4ade80; }
.price-original { color: #888; text-decoration: line-through; font-size: .9rem; }
.price-sale { color: #fb923c; }
.badge {
    display: inline-block; padding: 2px 8px; border-radius: 10px;
    font-size: .7rem; font-weight: 600; margin: 2px;
}
.badge-organic { background: #065f46; color: #6ee7b7; }
.badge-local   { background: #1e3a5f; color: #93c5fd; }
.badge-gf      { background: #713f12; color: #fcd34d; }
.badge-vegan   { background: #365314; color: #bef264; }
.badge-sale    { background: #7f1d1d; color: #fca5a5; }
.badge-sustainable { background: #4a1d7a; color: #d3b0f7; }
.savings-bar {
    background: #1a1a2e; border-radius: 6px; overflow: hidden;
    height: 22px; margin: 4px 0; position: relative;
}
.savings-fill {
    height: 100%; border-radius: 6px;
    background: linear-gradient(90deg, #059669, #34d399);
    display: flex; align-items: center; padding-left: 8px;
    font-size: .72rem; font-weight: 600; color: #fff;
}
.cart-item {
    display: flex; justify-content: space-between; align-items: center;
    padding: .3rem 0; font-size: .82rem; border-bottom: 1px solid #262730;
}
.cart-total {
    font-size: 1.1rem; font-weight: 700; padding: .5rem 0;
    color: #4ade80; text-align: right;
}
.neg-log {
    background: #0f172a; border: 1px solid #1e293b;
    border-radius: 6px; padding: .5rem .7rem; margin: .2rem 0;
    font-size: .78rem; font-family: monospace; color: #94a3b8;
}
</style>
""", unsafe_allow_html=True)


# =====================================================================
#  DATA LOADERS
# =====================================================================

@st.cache_resource(show_spinner=False)
def load_shops():
    """Load store agents and build semantic search embeddings."""
    client = OpenAI(base_url=LLM_BASE_URL, api_key=DEEPSEEK_API_KEY)
    shop_agents = {
        sid: ShopAgent(path, llm_client=client,
                       negotiation_model=DEEPSEEK_MODEL)
        for sid, path in STORE_FILES.items()
    }
    for shop in shop_agents.values():
        shop.build_embeddings()
    return shop_agents


def load_profiles():
    out = {}
    for p in sorted(PROFILE_DIR.glob("*.json")):
        with open(p) as f:
            d = json.load(f)
            out[d["name"]] = d
    return out


def load_all_items():
    items = []
    for sid, path in STORE_FILES.items():
        with open(path) as f:
            data = json.load(f)
        store_name = data["store_name"]
        margins = data.get("category_margins", {})
        promos = {p["item_id"]: p for p in data.get("promotions", [])}
        for item in data["items"]:
            cost_margin = margins.get(item["category"], 0.30)
            cost = item.get("cost", round(item["price"] * (1 - cost_margin), 2))
            promo = promos.get(item["item_id"])
            items.append({
                **item, "store_id": sid, "store_name": store_name,
                "cost": cost,
                "margin_pct": round((item["price"] - cost) / item["price"] * 100, 1),
                "promo": promo,
            })
    return items


with st.spinner("Building semantic search embeddings for all stores…"):
    shops = load_shops()
profiles = load_profiles()
init_cart()

# ── Checkout negotiation ─────────────────────────────────────────────────

def _negotiate_cart(cart, shops_dict, all_items):
    results = []
    for c in cart:
        base = c["name"].replace("Organic ", "").replace("organic ", "").lower()
        alternatives = [
            i for i in all_items
            if i["store_id"] != c["store_id"]
            and base in i["name"].replace("Organic ", "").replace("organic ", "").lower()
            and i["price"] < c["price"]
        ]

        if alternatives:
            cheapest = min(alternatives, key=lambda x: x["price"])
            shop = shops_dict.get(c["store_id"])
            if shop:
                neg = shop.negotiate_price(
                    c["item_id"], cheapest["store_name"], cheapest["price"])
                final = neg.get("final_price",
                                neg.get("counter_price", c["price"]))
                msg = neg.get("message", "")
                sweeteners = neg.get("sweeteners", [])
                desc = msg
                if sweeteners:
                    desc += f" (+ {', '.join(sweeteners)})"
                pct = round((c["price"] - final) / c["price"] * 100, 1) if c["price"] else 0
                results.append({
                    "item": c, "final_price": final,
                    "negotiation": neg,
                    "competitor": cheapest["store_name"],
                    "competitor_price": cheapest["price"],
                    "description": desc,
                    "margin_given": round(c["price"] - final, 2),
                    "discount_pct": pct,
                    "prompt": (f"Price-match {c['name']} at {c['store_name']} "
                               f"(${c['price']:.2f}) against "
                               f"{cheapest['store_name']} (${cheapest['price']:.2f})"),
                })
                continue

        results.append({
            "item": c, "final_price": c["price"],
            "negotiation": None,
            "description": "Best price — no cheaper alternative found",
            "margin_given": 0, "discount_pct": 0, "prompt": None,
        })
    return results


# =====================================================================
#  SIDEBAR
# =====================================================================

with st.sidebar:
    st.title("🛒 Agentic Retail")
    st.caption("Personal shopping agents that compare, negotiate, and buy.")
    st.divider()

    customer_name = st.selectbox("Customer", list(profiles.keys()))
    profile = profiles[customer_name]
    model = st.selectbox("Agent model", MODEL_LIST)

    st.divider()
    st.subheader("Profile")
    grocery = profile.get("groceries", {})
    clothing = profile.get("clothing", {})

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Groceries**")
        st.markdown(f"Diet: {', '.join(grocery.get('dietary', [])) or '—'}")
        st.markdown(f"Allergies: {', '.join(grocery.get('allergies', [])) or '—'}")
        st.markdown(f"Organic: {grocery.get('organic_preference', '—')}")
        st.markdown(f"Budget: ${grocery.get('weekly_budget', '?')}/wk")
    with c2:
        st.markdown("**Clothing**")
        sz = clothing.get("sizes", {})
        st.markdown(f"Sizes: {sz.get('top','?')}/{sz.get('bottom','?')}/{sz.get('shoes','?')}")
        st.markdown(f"Style: {', '.join(clothing.get('style', []))}")
        st.markdown(f"Avoid: {', '.join(clothing.get('avoid_materials', [])) or '—'}")
        st.markdown(f"Budget: ${clothing.get('budget_per_item', '?')}/item")

    st.divider()
    st.subheader("Stores")
    for sid, shop in shops.items():
        st.markdown(
            f'<span class="store-tag store-{sid}">{shop.store_name}</span> '
            f'{shop.description}', unsafe_allow_html=True)

    # ── cart (sidebar) ───────────────────────────────────────────────
    st.divider()
    cart = st.session_state.cart
    st.subheader(f"🛒 Cart ({sum(c['qty'] for c in cart)} items)")

    checkout_results = st.session_state.get("checkout_results")
    negotiate_log = st.session_state.get("negotiate_log")

    if cart and not checkout_results:
        for c in cart:
            st.markdown(
                f'<div class="cart-item">'
                f'<span>{c["name"]} ×{c["qty"]}</span>'
                f'<span>${c["price"] * c["qty"]:.2f}</span>'
                f'</div>', unsafe_allow_html=True)
            st.caption(f'{c["store_name"]} · ${c["price"]:.2f}/{c["unit"]}')

        total = cart_total()
        margin = cart_margin()
        st.markdown(f'<div class="cart-total">Total: ${total:.2f}</div>',
                    unsafe_allow_html=True)
        if total:
            st.caption(f"Shop margin: ${margin:.2f} ({margin / total * 100:.0f}%)")

        bc1, bc2 = st.columns(2)
        if bc1.button("Checkout", type="primary"):
            with st.spinner("Agent is negotiating…"):
                st.session_state.checkout_results = _negotiate_cart(
                    cart, shops, load_all_items())
            st.rerun()
        if bc2.button("Clear cart"):
            st.session_state.cart = []
            st.rerun()

    elif checkout_results:
        total_orig = 0.0
        total_final = 0.0
        total_margin_lost = 0.0

        for r in checkout_results:
            c = r["item"]
            orig = c["price"] * c["qty"]
            fp = r.get("final_price", c["price"])
            final = fp * c["qty"]
            saved = orig - final
            total_orig += orig
            total_final += final
            total_margin_lost += saved

            icon = "✅" if saved > 0 else "—"
            st.markdown(
                f'<div class="cart-item">'
                f'<span>{icon} {c["name"]} ×{c["qty"]}</span>'
                f'<span>${final:.2f}</span>'
                f'</div>', unsafe_allow_html=True)
            if saved > 0:
                st.caption(f'~~${orig:.2f}~~ → ${final:.2f} · '
                           f'Save ${saved:.2f} ({r.get("discount_pct",0):.0f}%)')
            else:
                st.caption(f'${orig:.2f} · {r["description"]}')

        total_saved = total_orig - total_final
        st.markdown(f'<div class="cart-total">Total: ${total_final:.2f}</div>',
                    unsafe_allow_html=True)
        if total_saved > 0:
            st.success(f"Savings: **${total_saved:.2f}**")
            st.caption(f"Shop margin given away: ${total_margin_lost:.2f}")

        if negotiate_log:
            with st.expander("📝 Negotiation Log", expanded=False):
                for entry in negotiate_log:
                    st.markdown(f'<div class="neg-log">{entry}</div>',
                                unsafe_allow_html=True)

        ob1, ob2, ob3 = st.columns(3)
        if ob1.button("🤝 Negotiate more", type="secondary"):
            with st.spinner("Agent re-negotiating…"):
                new_results = _negotiate_cart(
                    [r["item"] for r in checkout_results],
                    shops, load_all_items())
                log = st.session_state.get("negotiate_log", [])
                for old, new in zip(checkout_results, new_results):
                    if new.get("prompt"):
                        log.append(
                            f"<b>Prompt:</b> {new['prompt']}<br>"
                            f"<b>Response:</b> {new['description']}<br>"
                            f"<b>Discount:</b> {new.get('discount_pct',0):.1f}% "
                            f"(${new.get('margin_given',0):.2f})")
                    if new["final_price"] < old["final_price"]:
                        old.update(new)
                st.session_state.negotiate_log = log
                st.session_state.checkout_results = checkout_results
            st.rerun()

        if ob2.button("Confirm order", type="primary"):
            st.success(f"Order confirmed! ${total_final:.2f}")
            st.session_state.cart = []
            st.session_state.checkout_results = None
            st.session_state.negotiate_log = None
            st.rerun()
        if ob3.button("Cancel"):
            st.session_state.checkout_results = None
            st.session_state.negotiate_log = None
            st.rerun()

    else:
        st.caption("Cart is empty. Add items from Visual or Numbers tabs.")

    st.divider()
    if st.button("Reset conversation"):
        st.session_state.pop("messages", None)
        st.session_state.pop("agent", None)
        st.rerun()


# =====================================================================
#  TABS
# =====================================================================

tab_shop, tab_visual, tab_numbers, tab_negotiate, tab_eval = st.tabs([
    "🛒 Shopping Agent", "🎨 Visual Shopping",
    "🔢 Numbers-based Shopping", "🤝 Autonomous Negotiation",
    "📊 Evaluation Harness",
])

# chat_input must live at the top level (not inside a tab) to pin to bottom
chat_prompt = st.chat_input(
    f"What can I help you shop for, {customer_name}?")

with tab_shop:
    render_shop(profiles, shops, customer_name, model, chat_prompt)

with tab_visual:
    render_visual(load_all_items)

with tab_numbers:
    render_numbers(load_all_items)

with tab_negotiate:
    render_negotiate(profiles, MODEL_LIST, STORE_FILES, load_all_items)

with tab_eval:
    render_eval(profiles, MODEL_LIST, STORE_FILES)
