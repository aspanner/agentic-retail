"""Tab 5: Evaluation Harness — run all model permutations with comparison."""

import itertools
import json
import time

import mlflow
import streamlit as st
from openai import OpenAI

from agents.metrics import analyze_results, compute_cost
from agents.personal import PersonalAgent
from agents.scenarios import SCENARIOS
from agents.shop import NEGOTIATION_STRATEGIES, ShopAgent
from config.settings import DEEPSEEK_API_KEY, LLM_BASE_URL, MODELS
from tabs.helpers import metric_card, render_thinking, _render_tool_result


def render(profiles, model_list, store_files):
    st.header("Evaluation Harness — All Model Permutations")

    cfg_col, res_col = st.columns([1, 2.5])

    with cfg_col:
        st.subheader("Configuration")
        strategy_opts = list(NEGOTIATION_STRATEGIES.keys()) + ["store_default"]
        eval_strategy = st.selectbox("Negotiation strategy", strategy_opts,
                                     key="es_strat")
        eval_customer = st.selectbox("Customer profile",
                                     list(profiles.keys()), key="ec_cust")
        st.divider()

        st.subheader("Token Pricing")
        input_cpm = st.number_input("Input ($/1M tokens)", value=0.14,
                                    step=0.01, format="%.2f", key="ec_icpm")
        output_cpm = st.number_input("Output ($/1M tokens)", value=0.14,
                                     step=0.01, format="%.2f", key="ec_ocpm")
        st.divider()

        st.subheader("Models")
        st.caption(f"**{len(model_list)}** models → "
                   f"**{len(model_list) ** 2}** buyer×shop permutations "
                   f"per scenario")
        for m in model_list:
            st.markdown(f"- `{m}`")

        st.divider()
        run_btn = st.button("▶  Run All Permutations", type="primary",
                            key="eval_run")

    with res_col:
        if not run_btn:
            st.subheader("Scenarios & Prompts")
            st.caption("Toggle scenarios on/off and edit prompts before "
                       "running. Each scenario will be run with **every** "
                       "buyer×shop model combination.")
            selected: dict[str, bool] = {}
            for sc in SCENARIOS:
                cb_col, prompt_col = st.columns([0.08, 0.92])
                with cb_col:
                    selected[sc["id"]] = st.checkbox(
                        "on", value=True, key=f'ec_sc_{sc["id"]}',
                        label_visibility="collapsed")
                with prompt_col:
                    st.text_area(
                        f'{sc["icon"]} {sc["name"]}',
                        value=sc["prompt"], height=80,
                        key=f'ec_prompt_{sc["id"]}',
                        disabled=not selected[sc["id"]])
        else:
            selected = {
                sc["id"]: st.session_state.get(f'ec_sc_{sc["id"]}', True)
                for sc in SCENARIOS
            }
            chosen = [s for s in SCENARIOS if selected.get(s["id"])]
            if not chosen:
                st.warning("Select at least one scenario.")
                return

            permutations = list(itertools.product(model_list, model_list))
            total_runs = len(chosen) * len(permutations)
            st.info(f"Running **{total_runs}** evaluations: "
                    f"{len(chosen)} scenarios × {len(permutations)} "
                    f"model permutations")

            progress = st.progress(0, text="Starting…")
            all_results: list[dict] = []
            run_idx = 0

            for scenario in chosen:
                prompt_key = f'ec_prompt_{scenario["id"]}'
                prompt_text = st.session_state.get(prompt_key,
                                                   scenario["prompt"])

                st.header(f'{scenario["icon"]}  {scenario["name"]}')

                for buyer_model, shop_model in permutations:
                    run_idx += 1
                    label = (f"Buyer: {buyer_model}  →  Shop: {shop_model}")
                    progress.progress(
                        run_idx / total_runs,
                        text=f"[{run_idx}/{total_runs}] {scenario['name']} — "
                             f"{buyer_model} vs {shop_model}")

                    result = _run_permutation(
                        scenario, prompt_text, buyer_model, shop_model,
                        eval_strategy, eval_customer, profiles,
                        input_cpm, output_cpm, store_files, label,
                    )
                    all_results.append(result)

            progress.progress(1.0, text="Complete!")

            _render_comparison_summary(all_results)


def _run_permutation(sc, prompt_text, buyer_model, shop_model, strategy,
                     cust_name, all_profiles, input_cpm, output_cpm,
                     store_files, label):
    """Run one scenario with one buyer/shop model pair and render results."""
    profile = all_profiles.get(
        cust_name,
        all_profiles.get(sc["customer"], list(all_profiles.values())[0]))

    with st.expander(f"🔄 {label}", expanded=False):
        st.caption(f'Customer: {profile["name"]}  ·  Strategy: {strategy}')

        shop_client = OpenAI(base_url=LLM_BASE_URL,
                             api_key=MODELS.get(shop_model, DEEPSEEK_API_KEY))
        eval_shops = {
            sid: ShopAgent(path, llm_client=shop_client,
                           negotiation_model=shop_model, collect_metrics=True)
            for sid, path in store_files.items()
        }
        if strategy != "store_default":
            for s in eval_shops.values():
                s.set_negotiation_strategy(strategy)

        eval_agent = PersonalAgent(profile, eval_shops, buyer_model,
                                   collect_metrics=True)

        with st.spinner(f"Running {buyer_model} vs {shop_model}…"):
            t0 = time.monotonic()
            response = eval_agent.chat(prompt_text)
            wall_ms = round((time.monotonic() - t0) * 1000, 1)

        buyer_metrics = list(eval_agent.call_metrics)
        shop_metrics = [m for s in eval_shops.values()
                        for m in s.negotiation_metrics]
        all_llm = buyer_metrics + shop_metrics
        tool_calls = response.get("tool_calls", [])
        analysis = analyze_results(tool_calls, eval_shops)

        bp = sum(m.get("prompt_tokens", 0) for m in buyer_metrics)
        bc = sum(m.get("completion_tokens", 0) for m in buyer_metrics)
        sp = sum(m.get("prompt_tokens", 0) for m in shop_metrics)
        sc_ = sum(m.get("completion_tokens", 0) for m in shop_metrics)
        buyer_tok_cost = compute_cost(bp, bc, input_cpm, output_cpm)
        shop_tok_cost = compute_cost(sp, sc_, input_cpm, output_cpm)

        goods_total = sum(m["Price"] for m in analysis.get("margins", []))
        goods_margin = sum(m["Price"] - m["Cost"]
                           for m in analysis.get("margins", []))
        margin_pct = (goods_margin / goods_total * 100) if goods_total else 0

        neg_savings = analysis.get("negotiation_savings", 0)
        total_savings = analysis.get("total_savings", 0)

        negotiations = analysis.get("negotiations", [])
        orders = analysis.get("orders", [])

        has_orders = len(orders) > 0
        has_negotiations = len(negotiations) > 0
        neg_accepted = sum(
            1 for n in negotiations if n.get("response") == "matched")
        neg_countered = sum(
            1 for n in negotiations if n.get("response") == "counter_offer")

        # ── Log to MLflow ────────────────────────────────────────────
        thinking_blocks = response.get("thinking", [])
        conversation_history = list(eval_agent.history)

        try:
            with mlflow.start_run(
                    run_name=f"{sc['name']} — {buyer_model} vs {shop_model}"):
                mlflow.log_params({
                    "scenario": sc["id"],
                    "buyer_model": buyer_model,
                    "shop_model": shop_model,
                    "negotiation_strategy": strategy,
                    "customer": profile["name"],
                    "type": "eval_harness_permutation",
                })
                mlflow.log_metrics({
                    "wall_time_ms": wall_ms,
                    "tool_calls": len(tool_calls),
                    "buyer_llm_calls": len(buyer_metrics),
                    "shop_llm_calls": len(shop_metrics),
                    "buyer_prompt_tokens": bp,
                    "buyer_completion_tokens": bc,
                    "shop_prompt_tokens": sp,
                    "shop_completion_tokens": sc_,
                    "buyer_token_cost": buyer_tok_cost,
                    "shop_token_cost": shop_tok_cost,
                    "buyer_goods_cost": goods_total,
                    "shop_goods_margin": goods_margin,
                    "shop_goods_margin_pct": margin_pct,
                    "negotiation_savings": neg_savings,
                    "cross_store_savings": analysis.get("total_cross_savings", 0),
                    "total_savings": total_savings,
                    "orders_placed": len(orders),
                    "negotiations_attempted": len(negotiations),
                    "negotiations_accepted": neg_accepted,
                    "negotiations_countered": neg_countered,
                })
                mlflow.log_text(prompt_text, "prompt.txt")
                mlflow.log_text(response.get("content", ""),
                                "agent_response.txt")
                if thinking_blocks:
                    mlflow.log_text("\n---\n".join(thinking_blocks),
                                    "agent_reasoning.txt")
                mlflow.log_text(
                    json.dumps(conversation_history, default=str, indent=2),
                    "conversation_history.json")
                mlflow.log_text(
                    json.dumps(tool_calls, default=str, indent=2),
                    "tool_calls.json")
                per_call = []
                for m in all_llm:
                    per_call.append({
                        "role": m.get("role"), "model": m.get("model"),
                        "ttft_ms": m.get("ttft_ms"),
                        "total_ms": m.get("total_ms"),
                        "prompt_tokens": m.get("prompt_tokens"),
                        "completion_tokens": m.get("completion_tokens"),
                    })
                mlflow.log_text(json.dumps(per_call, indent=2),
                                "llm_call_details.json")
        except Exception:
            pass

        # ── Render inline results ────────────────────────────────────
        r1, r2, r3, r4 = st.columns(4)
        metric_card(r1, f"{wall_ms / 1000:.1f}s", "Time")
        metric_card(r2, str(len(tool_calls)), "Tool Calls")
        metric_card(r3, f"${total_savings:.2f}", "Total Savings")
        metric_card(r4, f"{margin_pct:.0f}%", "Shop Margin")

        # Show conversation
        st.markdown("**Agent Response:**")
        st.markdown(response.get("content", ""))

        if thinking_blocks:
            render_thinking(thinking_blocks)

        if negotiations:
            st.markdown("**Negotiation Outcomes:**")
            for n in negotiations:
                orig = n.get("original_price", 0)
                final = n.get("final_price", n.get("counter_price", orig))
                sweeteners = n.get("sweeteners", [])
                swt_str = f" + {', '.join(sweeteners)}" if sweeteners else ""
                status = n.get("response", "unknown")
                icon = "✅" if status == "matched" else "↩️"
                st.markdown(
                    f"{icon} **${orig:.2f} → ${final:.2f}**{swt_str} "
                    f"— {n.get('message', '')}")

        if tool_calls:
            with st.expander(f"🔧 Tool Calls ({len(tool_calls)})",
                             expanded=False):
                for tc in tool_calls:
                    args_s = ", ".join(
                        f"{k}={json.dumps(v)}" for k, v in tc["args"].items())
                    timing = f" — {tc.get('time_ms', 0):.0f}ms"
                    st.markdown(
                        f'<div class="tool-call-box">'
                        f'<strong>{tc["tool"]}</strong>({args_s}){timing}'
                        f'</div>', unsafe_allow_html=True)
                    _render_tool_result(tc["result"])

        st.caption("Logged to MLflow ✓")

    # ── Return summary data for comparison table ─────────────────────
    sale_prices = []
    for n in negotiations:
        final = n.get("final_price", n.get("counter_price"))
        if final is not None:
            sale_prices.append(final)

    return {
        "scenario": sc["name"],
        "scenario_id": sc["id"],
        "buyer_model": buyer_model,
        "shop_model": shop_model,
        "wall_s": round(wall_ms / 1000, 1),
        "tool_calls": len(tool_calls),
        "items_found": analysis.get("items_found", 0),
        "orders_placed": len(orders),
        "negotiations": len(negotiations),
        "neg_accepted": neg_accepted,
        "neg_countered": neg_countered,
        "sale_prices": sale_prices,
        "neg_savings": neg_savings,
        "cross_savings": analysis.get("total_cross_savings", 0),
        "total_savings": total_savings,
        "goods_total": goods_total,
        "goods_margin": goods_margin,
        "margin_pct": margin_pct,
        "buyer_tok_cost": buyer_tok_cost,
        "shop_tok_cost": shop_tok_cost,
        "total_tok_cost": buyer_tok_cost + shop_tok_cost,
    }


def _render_comparison_summary(all_results: list[dict]):
    """Render a comparison summary table across all permutations."""
    st.divider()
    st.header("📊 Comparison Summary")
    st.caption("All permutations side by side — sorted by total savings.")

    # ── Main comparison table ────────────────────────────────────────
    sorted_results = sorted(all_results, key=lambda r: -r["total_savings"])

    table_rows = []
    for r in sorted_results:
        sale_str = ", ".join(f"${p:.2f}" for p in r["sale_prices"]) or "—"
        neg_status = []
        if r["neg_accepted"]:
            neg_status.append(f"{r['neg_accepted']} accepted")
        if r["neg_countered"]:
            neg_status.append(f"{r['neg_countered']} countered")
        neg_str = ", ".join(neg_status) or ("—" if not r["negotiations"]
                                            else "no match needed")

        table_rows.append({
            "Scenario": r["scenario"],
            "Buyer Model": r["buyer_model"],
            "Shop Model": r["shop_model"],
            "Time (s)": r["wall_s"],
            "Tool Calls": r["tool_calls"],
            "Items Found": r["items_found"],
            "Orders": r["orders_placed"],
            "Negotiations": r["negotiations"],
            "Outcome": neg_str,
            "Sale Prices": sale_str,
            "Neg Savings ($)": f"{r['neg_savings']:.2f}",
            "Cross Savings ($)": f"{r['cross_savings']:.2f}",
            "Total Savings ($)": f"{r['total_savings']:.2f}",
            "Goods Cost ($)": f"{r['goods_total']:.2f}",
            "Shop Margin (%)": f"{r['margin_pct']:.1f}",
            "Token Cost ($)": f"{r['total_tok_cost']:.4f}",
        })

    st.dataframe(table_rows, width="stretch", hide_index=True, height=400)

    # ── Per-scenario best model summary ──────────────────────────────
    st.subheader("🏆 Best Permutation per Scenario")

    scenarios_seen = {}
    for r in sorted_results:
        sid = r["scenario_id"]
        if sid not in scenarios_seen:
            scenarios_seen[sid] = r

    best_rows = []
    for r in scenarios_seen.values():
        sale_str = ", ".join(f"${p:.2f}" for p in r["sale_prices"]) or "—"
        best_rows.append({
            "Scenario": r["scenario"],
            "Best Buyer": r["buyer_model"],
            "Best Shop": r["shop_model"],
            "Total Savings ($)": f"{r['total_savings']:.2f}",
            "Sale Prices": sale_str,
            "Shop Margin (%)": f"{r['margin_pct']:.1f}",
            "Time (s)": r["wall_s"],
            "Token Cost ($)": f"{r['total_tok_cost']:.4f}",
        })

    st.dataframe(best_rows, width="stretch", hide_index=True)

    # ── Aggregate model stats ────────────────────────────────────────
    st.subheader("📈 Aggregate Model Performance")

    buyer_stats: dict[str, list] = {}
    shop_stats: dict[str, list] = {}
    for r in all_results:
        buyer_stats.setdefault(r["buyer_model"], []).append(r)
        shop_stats.setdefault(r["shop_model"], []).append(r)

    st.markdown("**As Buyer Agent:**")
    buyer_rows = []
    for model, runs in sorted(buyer_stats.items()):
        avg_savings = sum(r["total_savings"] for r in runs) / len(runs)
        avg_time = sum(r["wall_s"] for r in runs) / len(runs)
        avg_tools = sum(r["tool_calls"] for r in runs) / len(runs)
        avg_cost = sum(r["total_tok_cost"] for r in runs) / len(runs)
        total_neg = sum(r["negotiations"] for r in runs)
        total_accepted = sum(r["neg_accepted"] for r in runs)
        buyer_rows.append({
            "Model": model,
            "Runs": len(runs),
            "Avg Savings ($)": f"{avg_savings:.2f}",
            "Avg Time (s)": f"{avg_time:.1f}",
            "Avg Tool Calls": f"{avg_tools:.1f}",
            "Negotiations": total_neg,
            "Accepted": total_accepted,
            "Avg Token Cost ($)": f"{avg_cost:.4f}",
        })
    st.dataframe(buyer_rows, width="stretch", hide_index=True)

    st.markdown("**As Shop Agent:**")
    shop_rows = []
    for model, runs in sorted(shop_stats.items()):
        avg_margin = sum(r["margin_pct"] for r in runs) / len(runs)
        avg_margin_given = sum(r["neg_savings"] for r in runs) / len(runs)
        total_neg = sum(r["negotiations"] for r in runs)
        total_accepted = sum(r["neg_accepted"] for r in runs)
        total_countered = sum(r["neg_countered"] for r in runs)
        shop_rows.append({
            "Model": model,
            "Runs": len(runs),
            "Avg Shop Margin (%)": f"{avg_margin:.1f}",
            "Avg Margin Given ($)": f"{avg_margin_given:.2f}",
            "Negotiations": total_neg,
            "Accepted": total_accepted,
            "Countered": total_countered,
        })
    st.dataframe(shop_rows, width="stretch", hide_index=True)
