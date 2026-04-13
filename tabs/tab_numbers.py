"""Tab 3: Numbers-based Shopping — data tables with add-to-cart."""

import streamlit as st

from tabs.helpers import add_to_cart, render_cart_panel


def render(load_all_items):
    st.header("🔢 Numbers-based Shopping")
    st.caption("Full data tables with shopping capability.")

    all_items_num = load_all_items()
    num_filter_col, num_main_col = st.columns([1, 3])

    with num_filter_col:
        st.subheader("Filters")
        num_cats = sorted({i["category"] for i in all_items_num})
        num_sel_cats = st.multiselect("Categories", num_cats,
                                      default=num_cats, key="num_cats")
        num_stores_list = sorted({i["store_name"] for i in all_items_num})
        num_sel_stores = st.multiselect("Stores", num_stores_list,
                                        default=num_stores_list,
                                        key="num_stores")
        render_cart_panel("num")

    num_filtered = [
        i for i in all_items_num
        if i["category"] in num_sel_cats
        and i["store_name"] in num_sel_stores
    ]

    with num_main_col:
        st.subheader("Catalog Overview")
        ov1, ov2, ov3, ov4 = st.columns(4)
        prices = [i["price"] for i in num_filtered]
        margins_pct = [i["margin_pct"] for i in num_filtered]
        on_sale = [i for i in num_filtered if i.get("promo")]
        ov1.metric("Total Items", len(num_filtered))
        ov2.metric("Avg Price",
                   f"${sum(prices)/len(prices):.2f}" if prices else "$0")
        ov3.metric("Avg Margin",
                   f"{sum(margins_pct)/len(margins_pct):.1f}%"
                   if margins_pct else "0%")
        ov4.metric("On Sale", len(on_sale))
        st.divider()

        st.subheader("Shop from the table")
        st.caption("Set a quantity and click **Add selected to cart**.")
        table_rows = []
        for i in sorted(num_filtered,
                        key=lambda x: (x["store_name"], x["category"],
                                       x["name"])):
            promo = i.get("promo")
            table_rows.append({
                "Qty": 0,
                "Store": i["store_name"],
                "Category": i["category"],
                "Item": i["name"],
                "Brand": i.get("brand", ""),
                "Price ($)": i["price"],
                "Cost ($)": i["cost"],
                "Margin (%)": i["margin_pct"],
                "Stock": i.get("stock_quantity", 0),
                "Sale ($)": promo["sale_price"] if promo else None,
                "Disc (%)": promo.get("discount_pct") if promo else None,
                "_idx": num_filtered.index(i),
            })

        edited = st.data_editor(
            table_rows, width="stretch", hide_index=True, height=500,
            column_config={
                "Qty": st.column_config.NumberColumn(
                    "Qty", min_value=0, max_value=99, step=1, default=0,
                    width="small"),
                "_idx": None,
            },
            disabled=["Store", "Category", "Item", "Brand", "Price ($)",
                       "Cost ($)", "Margin (%)", "Stock", "Sale ($)",
                       "Disc (%)"],
            key="num_editor",
        )

        if st.button("Add selected to cart", key="num_add_cart",
                     type="primary"):
            added = 0
            for row in edited:
                if row["Qty"] > 0:
                    idx = row["_idx"]
                    item = num_filtered[idx]
                    add_to_cart(item, row["Qty"])
                    added += row["Qty"]
            if added:
                st.success(f"Added {added} item(s) to cart.")
                st.rerun()
            else:
                st.warning("Set Qty > 0 on items you want to add.")

        st.divider()

        st.subheader("Cross-Store Price Matrix")
        name_map: dict[str, dict[str, float]] = {}
        for i in num_filtered:
            base = i["name"].replace("Organic ", "").replace("organic ", "")
            name_map.setdefault(base, {})[i["store_name"]] = i["price"]

        matrix_rows = []
        for name, sp in sorted(name_map.items()):
            if len(sp) < 2:
                continue
            row: dict = {"Item": name}
            for sn in num_stores_list:
                row[sn] = f"${sp[sn]:.2f}" if sn in sp else "—"
            best, worst = min(sp.values()), max(sp.values())
            row["Spread ($)"] = f"{worst - best:.2f}"
            row["Spread (%)"] = (f"{(worst - best) / worst * 100:.1f}"
                                 if worst else "0")
            matrix_rows.append(row)

        if matrix_rows:
            st.dataframe(matrix_rows, width="stretch", hide_index=True)
        else:
            st.info("No overlapping items across selected stores.")

        st.divider()
        st.subheader("Margin Analysis")
        margin_tab_store, margin_tab_cat = st.tabs(["By Store", "By Category"])

        with margin_tab_store:
            store_agg: dict[str, list] = {}
            for i in num_filtered:
                store_agg.setdefault(i["store_name"], []).append(i)
            store_rows = []
            for sn, items in sorted(store_agg.items()):
                ps = [x["price"] for x in items]
                ms = [x["margin_pct"] for x in items]
                cs = [x["cost"] for x in items]
                store_rows.append({
                    "Store": sn, "Items": len(items),
                    "Avg Price ($)": round(sum(ps) / len(ps), 2),
                    "Avg Cost ($)": round(sum(cs) / len(cs), 2),
                    "Avg Margin (%)": round(sum(ms) / len(ms), 1),
                    "Min Margin (%)": round(min(ms), 1),
                    "Max Margin (%)": round(max(ms), 1),
                })
            st.dataframe(store_rows, width="stretch", hide_index=True)

        with margin_tab_cat:
            cat_agg: dict[str, list] = {}
            for i in num_filtered:
                cat_agg.setdefault(i["category"], []).append(i)
            cat_rows = []
            for cn, items in sorted(cat_agg.items()):
                ps = [x["price"] for x in items]
                ms = [x["margin_pct"] for x in items]
                cat_rows.append({
                    "Category": cn, "Items": len(items),
                    "Avg Price ($)": round(sum(ps) / len(ps), 2),
                    "Avg Margin (%)": round(sum(ms) / len(ms), 1),
                    "Price Range": f"${min(ps):.2f} – ${max(ps):.2f}",
                })
            st.dataframe(cat_rows, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Promotions Calendar")
        promo_rows = []
        for i in num_filtered:
            p = i.get("promo")
            if not p:
                continue
            promo_rows.append({
                "Store": i["store_name"], "Item": i["name"],
                "Regular ($)": i["price"], "Sale ($)": p["sale_price"],
                "Discount (%)": p.get("discount_pct", ""),
                "You Save ($)": round(i["price"] - p["sale_price"], 2),
                "Starts": p.get("starts", ""), "Ends": p.get("ends", ""),
                "Coupon": p.get("coupon_code") or "—",
            })
        if promo_rows:
            st.dataframe(promo_rows, width="stretch", hide_index=True)
        else:
            st.info("No promotions for selected filters.")
