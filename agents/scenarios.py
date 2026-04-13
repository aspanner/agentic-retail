"""Pre-defined evaluation scenarios for the agentic retail demo."""

SCENARIOS = [
    {
        "id": "weekly_groceries",
        "name": "Weekly Grocery Run",
        "icon": "🥬",
        "description": "Plan a week of vegetarian, gluten-free meals for two",
        "customer": "Alice",
        "prompt": (
            "Plan my grocery shopping for the week — I need vegetarian, "
            "gluten-free meals for two people. Find the best prices across "
            "stores and check for any upcoming sales."
        ),
    },
    {
        "id": "outfit_shopping",
        "name": "Outfit for an Event",
        "icon": "👔",
        "description": "Find a semi-formal outfit within budget",
        "customer": "Bob",
        "prompt": (
            "I have a semi-formal dinner next Friday. I need an outfit — "
            "something classic, no polyester. Budget is $300 total. "
            "Check if anything is on sale."
        ),
    },
    {
        "id": "price_comparison",
        "name": "Price Comparison",
        "icon": "💰",
        "description": "Compare almond milk prices across stores",
        "customer": "Alice",
        "prompt": (
            "I need almond milk. Compare prices at FreshMart and "
            "GreenGrocer and tell me which is the better deal. "
            "If one store is significantly cheaper, ask the more "
            "expensive store to price-match."
        ),
    },
    {
        "id": "sale_awareness",
        "name": "Sale Awareness",
        "icon": "🏷️",
        "description": "Check upcoming promotions before buying",
        "customer": "Alice",
        "prompt": (
            "I want to buy quinoa and some organic apples. Before I buy, "
            "check if any stores have upcoming sales on these items "
            "in the next week."
        ),
    },
    {
        "id": "cross_category",
        "name": "Cross-Category Bundle",
        "icon": "🏃",
        "description": "Running shoes + post-run smoothie ingredients",
        "customer": "Bob",
        "prompt": (
            "I need trail running shoes and ingredients for post-run "
            "smoothies — frozen berries, bananas, and protein powder. "
            "Find the best options across all stores."
        ),
    },
]
