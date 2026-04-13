"""Tab 4: Autonomous Negotiation — buyer vs shop multi-turn negotiation."""

import json

import mlflow
import streamlit as st
from openai import OpenAI

from agents.negotiation import run_negotiation
from agents.shop import NEGOTIATION_STRATEGIES
from config.settings import (
    DEEPSEEK_API_KEY, LLM_BASE_URL, MODELS, QWEN3_API_KEY,
)
from tabs.helpers import metric_card


def render(profiles, model_list, store_files, load_all_items):
    st.header("🤝 Autonomous Negotiation")
    st.caption("Watch two LLM agents negotiate price in real time — "
               "buyer vs shop, multiple rounds, until a deal or walk-away.")

    neg_cfg_col, neg_res_col = st.columns([1, 2.5])

    with neg_cfg_col:
        st.subheader("Setup")
        neg_buyer_model = st.selectbox("Buyer agent model", model_list,
                                       key="neg_bm")
        neg_shop_model = st.selectbox("Shop agent model", model_list,
                                      key="neg_sm")
        neg_strategy = st.selectbox(
            "Shop negotiation strategy",
            list(NEGOTIATION_STRATEGIES.keys()), key="neg_strat")
        neg_customer = st.selectbox("Customer profile",
                                    list(profiles.keys()), key="neg_cust")
        neg_max_rounds = st.slider("Max rounds", 2, 10, 6, key="neg_rounds")

        st.divider()
        st.subheader("Select an item to negotiate")
        neg_all_items = load_all_items()
        neg_item_names = sorted({
            f"{i['name']} @ {i['store_name']} (${i['price']:.2f})"
            for i in neg_all_items
        })
        neg_item_sel = st.selectbox("Item", neg_item_names, key="neg_item")

        neg_item = None
        if neg_item_sel:
            for i in neg_all_items:
                label = f"{i['name']} @ {i['store_name']} (${i['price']:.2f})"
                if label == neg_item_sel:
                    neg_item = i
                    break

        if neg_item:
            base = neg_item["name"].replace("Organic ", "").replace("organic ", "").lower()
            neg_alternatives = [
                i for i in neg_all_items
                if i["store_id"] != neg_item["store_id"]
                and base in i["name"].replace("Organic ", "").replace("organic ", "").lower()
            ]
            if neg_alternatives:
                cheapest = min(neg_alternatives, key=lambda x: x["price"])
                st.info(f"Competitor: **{cheapest['store_name']}** has "
                        f"*{cheapest['name']}* for **${cheapest['price']:.2f}**")
                neg_competitor_store = cheapest["store_name"]
                neg_competitor_price = cheapest["price"]
            else:
                st.warning("No cross-store alternative found. Enter a "
                           "competitor price manually.")
                neg_competitor_store = st.text_input(
                    "Competitor store", "OtherShop", key="neg_comp_store")
                neg_competitor_price = st.number_input(
                    "Competitor price ($)",
                    value=round(neg_item["price"] * 0.8, 2),
                    step=0.50, key="neg_comp_price")
        else:
            neg_competitor_store = ""
            neg_competitor_price = 0.0

        st.divider()
        neg_run = st.button("▶  Start Negotiation", type="primary",
                            key="neg_run")

    with neg_res_col:
        if not neg_run:
            st.info("Select an item and click **Start Negotiation** to "
                    "watch the buyer and shop agents negotiate.")
        elif not neg_item:
            st.warning("Please select an item first.")
        else:
            _run_negotiation(
                neg_item, neg_buyer_model, neg_shop_model, neg_strategy,
                neg_customer, neg_max_rounds, neg_competitor_store,
                neg_competitor_price, profiles, store_files,
            )


def _run_negotiation(neg_item, neg_buyer_model, neg_shop_model, neg_strategy,
                     neg_customer, neg_max_rounds, neg_competitor_store,
                     neg_competitor_price, profiles, store_files):
    strategy_data = NEGOTIATION_STRATEGIES[neg_strategy]
    cat_margins = {}
    for sid, path in store_files.items():
        with open(path) as f:
            d = json.load(f)
        if d["store_name"] == neg_item["store_name"]:
            cat_margins = d.get("category_margins", {})
            break

    buyer_client = OpenAI(
        base_url=LLM_BASE_URL,
        api_key=MODELS.get(neg_buyer_model, QWEN3_API_KEY))
    shop_client = OpenAI(
        base_url=LLM_BASE_URL,
        api_key=MODELS.get(neg_shop_model, DEEPSEEK_API_KEY))

    with st.spinner("Agents are negotiating…"):
        result = run_negotiation(
            item=neg_item,
            store_name=neg_item["store_name"],
            store_strategy=strategy_data,
            category_margins=cat_margins,
            competitor_store=neg_competitor_store,
            competitor_price=neg_competitor_price,
            buyer_profile=profiles[neg_customer],
            buyer_client=buyer_client,
            buyer_model=neg_buyer_model,
            shop_client=shop_client,
            shop_model=neg_shop_model,
            max_rounds=neg_max_rounds,
        )

    _log_negotiation_to_mlflow(result, neg_buyer_model, neg_shop_model,
                                neg_strategy, neg_customer, neg_max_rounds)
    _render_negotiation_results(result)


def _log_negotiation_to_mlflow(result, buyer_model, shop_model, strategy,
                                customer, max_rounds):
    try:
        mlflow.set_experiment("autonomous-negotiations")
        with mlflow.start_run(
                run_name=f"Negotiation: {result['item']} @ "
                         f"{result['store']}"):
            mlflow.log_params({
                "type": "autonomous_negotiation",
                "item": result["item"],
                "store": result["store"],
                "competitor": result["competitor"],
                "buyer_model": buyer_model,
                "shop_model": shop_model,
                "strategy": strategy,
                "customer": customer,
                "max_rounds": str(max_rounds),
                "outcome": result["outcome"],
                "deal_reached": str(result.get("deal_reached", False)),
            })
            mlflow.log_metrics({
                "original_price": result["original_price"],
                "competitor_price": result["competitor_price"],
                "final_price": result["final_price"],
                "discount_dollar": result["discount"],
                "discount_pct": result["discount_pct"],
                "margin_given_away": result["margin_given_away"],
                "shop_margin_after_pct": result["shop_margin_after"],
                "deal_reached": 1.0 if result.get("deal_reached") else 0.0,
                "rounds": result["rounds"],
                "total_ms": result["total_ms"],
                "buyer_llm_ms": result["buyer_ms"],
                "shop_llm_ms": result["shop_ms"],
            })

            transcript_md = []
            for t in result["transcript"]:
                role = "BUYER" if t["agent"] == "buyer" else "SHOP"
                swt = (f" + {', '.join(t['sweeteners'])}"
                       if t.get("sweeteners") else "")
                raw = t.get("raw_response", "")
                reasoning = t.get("reasoning", "")
                extra = ""
                if raw:
                    extra = (
                        f"\n\n<details><summary>Full LLM Response"
                        f"</summary>\n\n```\n{raw}\n```\n\n"
                        f"</details>")
                elif reasoning:
                    extra = (
                        f"\n\n<details><summary>Agent Reasoning"
                        f"</summary>\n\n{reasoning}\n\n</details>")
                transcript_md.append(
                    f"## Round {t['round']} — {role} "
                    f"({t['action']})\n"
                    f"**Price:** ${t.get('price', 0):.2f}{swt}\n\n"
                    f"**Message:** {t.get('message', '')}"
                    f"{extra}\n\n"
                    f"*Latency: {t.get('latency_ms', 0):.0f}ms*")
            mlflow.log_text(
                "\n\n---\n\n".join(transcript_md),
                "negotiation_transcript.md")
            mlflow.log_text(
                json.dumps(result["transcript"], default=str, indent=2),
                "negotiation_transcript.json")
            mlflow.log_text(result["buyer_system_prompt"],
                            "buyer_system_prompt.txt")
            mlflow.log_text(result["shop_system_prompt"],
                            "shop_system_prompt.txt")
            mlflow.log_text(
                f"Outcome: {result['outcome']}\n"
                f"Deal reached: {result.get('deal_reached', False)}\n"
                f"Original: ${result['original_price']:.2f}\n"
                f"Final: ${result['final_price']:.2f}\n"
                f"Discount: ${result['discount']:.2f} "
                f"({result['discount_pct']:.1f}%)\n"
                f"Margin given away: "
                f"${result['margin_given_away']:.2f}\n"
                f"Shop margin after: "
                f"{result['shop_margin_after']:.1f}%\n"
                f"Rounds: {result['rounds']}\n"
                f"Time: {result['total_ms']/1000:.1f}s",
                "outcome_summary.txt")
        mlflow.set_experiment("agentic-retail-eval")
    except Exception:
        pass


def _render_negotiation_results(result):
    outcome_labels = {
        "buyer_accepted": "✅ Buyer accepted the shop's offer",
        "shop_accepted": "✅ Shop accepted the buyer's offer",
        "buyer_walked_away": "🚶 Buyer walked away — no deal",
        "shop_rejected": "🚫 Shop rejected — no deal",
        "max_rounds": "⏱️ Max rounds reached",
        "no_deal": "❌ No deal",
    }

    st.subheader(outcome_labels.get(result["outcome"], result["outcome"]))

    mc1, mc2, mc3, mc4 = st.columns(4)
    metric_card(mc1, f"${result['original_price']:.2f}", "Original Price")
    metric_card(mc2, f"${result['final_price']:.2f}", "Final Price")
    metric_card(mc3, f"${result['discount']:.2f} "
                     f"({result['discount_pct']:.0f}%)", "Shopper Savings")
    metric_card(mc4, f"{result['shop_margin_after']:.0f}%",
                "Shop Margin After")

    mc5, mc6, mc7, mc8 = st.columns(4)
    metric_card(mc5, str(result["rounds"]), "Rounds")
    metric_card(mc6, f"{result['total_ms']/1000:.1f}s", "Total Time")
    metric_card(mc7, f"{result['buyer_ms']/1000:.1f}s", "Buyer LLM Time")
    metric_card(mc8, f"{result['shop_ms']/1000:.1f}s", "Shop LLM Time")

    st.divider()
    st.subheader("Negotiation Transcript")

    for entry in result["transcript"]:
        is_buyer = entry["agent"] == "buyer"
        role_icon = "🛒" if is_buyer else "🏪"
        role_name = "Buyer Agent" if is_buyer else "Shop Agent"
        action = entry["action"]
        price = entry.get("price", 0)
        msg = entry.get("message", "")
        latency = entry.get("latency_ms", 0)
        swt = entry.get("sweeteners", [])

        with st.chat_message("user" if is_buyer else "assistant"):
            action_tag = {
                "offer": "💬 Offers", "accept": "✅ Accepts",
                "walk_away": "🚶 Walks away",
                "counter": "↩️ Counters", "reject": "🚫 Rejects",
            }.get(action, action)

            header = (f"**{role_icon} {role_name}** · Round "
                      f"{entry['round']} · {action_tag} "
                      f"**${price:.2f}**")
            if swt:
                header += f" + {', '.join(swt)}"
            st.markdown(header)
            st.markdown(msg)
            st.caption(f"Latency: {latency:.0f}ms · "
                       f"Model: {result['buyer_model'] if is_buyer else result['shop_model']}")

    st.divider()
    with st.expander("🔧 System Prompts", expanded=False):
        st.markdown("**Buyer Agent System Prompt:**")
        st.code(result["buyer_system_prompt"], language=None)
        st.markdown("**Shop Agent System Prompt:**")
        st.code(result["shop_system_prompt"], language=None)

    st.caption("Logged to MLflow ✓ (transcript, prompts, reasoning, outcome)")
