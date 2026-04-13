"""Tab 2: Visual Shopping — browse, compare, and add to cart visually."""

import streamlit as st

from tabs.helpers import (
    add_to_cart, render_cart_panel, render_comparison_visual,
    render_product_card,
)


def render(load_all_items):
    st.header("🎨 Visual Shopping Experience")
    st.caption("Browse, compare, and add to cart visually.")

    all_items = load_all_items()
    vis_col_filter, vis_col_main = st.columns([1, 3])

    with vis_col_filter:
        st.subheader("Filters")
        all_cats = sorted({i["category"] for i in all_items})
        vis_cat = st.multiselect("Categories", all_cats, default=all_cats,
                                 key="vis_cat")
        all_stores = sorted({i["store_name"] for i in all_items})
        vis_stores = st.multiselect("Stores", all_stores, default=all_stores,
                                    key="vis_stores")
        vis_max_price = st.slider("Max price ($)", 0.0, 250.0, 250.0,
                                  step=5.0, key="vis_price")
        vis_organic = st.checkbox("Organic only", key="vis_org")
        vis_on_sale = st.checkbox("On sale only", key="vis_sale")
        vis_sort = st.selectbox("Sort by", ["Price (low→high)",
                                            "Price (high→low)", "Name A-Z",
                                            "Margin % (high→low)"],
                                key="vis_sort")
        render_cart_panel("vis")

    filtered = [
        i for i in all_items
        if i["category"] in vis_cat
        and i["store_name"] in vis_stores
        and i["price"] <= vis_max_price
        and (not vis_organic or i.get("attributes", {}).get("organic"))
        and (not vis_on_sale or i.get("promo"))
    ]

    sort_map = {
        "Price (low→high)": lambda x: x["price"],
        "Price (high→low)": lambda x: -x["price"],
        "Name A-Z": lambda x: x["name"],
        "Margin % (high→low)": lambda x: -x["margin_pct"],
    }
    filtered.sort(key=sort_map.get(vis_sort, lambda x: x["price"]))

    with vis_col_main:
        st.markdown(f"**{len(filtered)}** products match your filters")

        name_groups: dict[str, list] = {}
        for it in filtered:
            base = it["name"].replace("Organic ", "").replace("organic ", "")
            name_groups.setdefault(base, []).append(it)
        multi_store = {k: v for k, v in name_groups.items() if len(v) > 1}

        if multi_store:
            st.subheader("💡 Price Comparisons Across Stores")
            for gname, gitems in sorted(multi_store.items()):
                render_comparison_visual(gitems, gname)
            st.divider()

        st.subheader("All Products")
        cols_per_row = 3
        for row_start in range(0, len(filtered), cols_per_row):
            cols = st.columns(cols_per_row)
            for idx, col in enumerate(cols):
                pos = row_start + idx
                if pos < len(filtered):
                    with col:
                        render_product_card(filtered[pos],
                                            key_prefix="vis_")
