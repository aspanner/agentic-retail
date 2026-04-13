"""Tests for ShopAgent — catalog search, quotes, promotions, negotiation, and orders."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from agents.shop import ShopAgent, NEGOTIATION_STRATEGIES, _item_text, embed_texts

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "stores"


@pytest.fixture
def freshmart():
    return ShopAgent(DATA_DIR / "freshmart.json")


@pytest.fixture
def greengrocer():
    return ShopAgent(DATA_DIR / "greengrocer.json")


@pytest.fixture
def stylehub():
    return ShopAgent(DATA_DIR / "stylehub.json")


# ── Basic construction ───────────────────────────────────────────────────

class TestShopAgentInit:
    def test_store_id(self, freshmart):
        assert freshmart.store_id == "freshmart"

    def test_store_name(self, freshmart):
        assert freshmart.store_name == "FreshMart"

    def test_description(self, freshmart):
        assert "grocery" in freshmart.description.lower()

    def test_categories(self, freshmart):
        assert "produce" in freshmart.categories

    def test_items_populated(self, freshmart):
        assert len(freshmart.items) > 0

    def test_category_margins(self, freshmart):
        margins = freshmart.category_margins
        assert "produce" in margins
        assert 0 < margins["produce"] < 1


# ── Public accessors ─────────────────────────────────────────────────────

class TestPublicAccessors:
    def test_get_item_exists(self, freshmart):
        item = freshmart.get_item("FM-001")
        assert item is not None
        assert item["name"] == "Fuji Apples"

    def test_get_item_missing(self, freshmart):
        assert freshmart.get_item("NONEXISTENT") is None

    def test_get_cost(self, freshmart):
        item = freshmart.get_item("FM-001")
        cost = freshmart.get_cost(item)
        assert 0 < cost < item["price"]

    def test_items_returns_copy(self, freshmart):
        items = freshmart.items
        items["fake"] = {}
        assert "fake" not in freshmart.items


# ── Keyword search (no embeddings) ───────────────────────────────────────

class TestKeywordSearch:
    def test_search_by_name(self, freshmart):
        result = freshmart.search("apples")
        assert result["total_found"] > 0
        assert result["search_mode"] == "keyword"
        assert any("Apple" in r["name"] for r in result["results"])

    def test_search_no_match(self, freshmart):
        result = freshmart.search("xyznonexistent")
        assert result["total_found"] == 0

    def test_search_max_price(self, freshmart):
        result = freshmart.search("", max_price=3.00)
        for r in result["results"]:
            assert r["price"] <= 3.00

    def test_search_category_filter(self, freshmart):
        result = freshmart.search("organic", category="produce")
        for r in result["results"]:
            assert r["category"] == "produce"

    def test_search_returns_store_name(self, freshmart):
        result = freshmart.search("milk")
        if result["total_found"] > 0:
            assert result["results"][0]["store"] == "FreshMart"


# ── Semantic search (with mocked embeddings) ─────────────────────────────

class TestSemanticSearch:
    def test_search_mode_semantic_when_embeddings_present(self, freshmart):
        n = len(freshmart.data["items"])
        freshmart._embeddings = np.random.randn(n, 768).astype(np.float32)
        norms = np.linalg.norm(freshmart._embeddings, axis=1, keepdims=True)
        freshmart._embeddings /= norms

        with patch("agents.shop.embed_texts") as mock_embed:
            mock_embed.return_value = np.random.randn(1, 768).astype(np.float32)
            mock_embed.return_value /= np.linalg.norm(mock_embed.return_value)
            result = freshmart.search("smoothie ingredients")

        assert result["search_mode"] == "semantic"

    def test_search_respects_max_price(self, freshmart):
        n = len(freshmart.data["items"])
        freshmart._embeddings = np.ones((n, 768), dtype=np.float32)
        norms = np.linalg.norm(freshmart._embeddings, axis=1, keepdims=True)
        freshmart._embeddings /= norms

        with patch("agents.shop.embed_texts") as mock_embed:
            mock_embed.return_value = np.ones((1, 768), dtype=np.float32)
            mock_embed.return_value /= np.linalg.norm(mock_embed.return_value)
            result = freshmart.search("anything", max_price=2.00)

        for r in result["results"]:
            assert r["price"] <= 2.00


# ── Price quote ──────────────────────────────────────────────────────────

class TestPriceQuote:
    def test_quote_valid_item(self, freshmart):
        quote = freshmart.get_quote("FM-001")
        assert "error" not in quote
        assert quote["name"] == "Fuji Apples"
        assert quote["regular_price"] == 3.49

    def test_quote_invalid_item(self, freshmart):
        quote = freshmart.get_quote("NONEXISTENT")
        assert "error" in quote


# ── Promotions ───────────────────────────────────────────────────────────

class TestPromotions:
    def test_get_promotions(self, freshmart):
        result = freshmart.get_promotions()
        assert result["store"] == "FreshMart"
        assert isinstance(result["promotions"], list)

    def test_promotions_have_required_fields(self, freshmart):
        result = freshmart.get_promotions(days_ahead=30)
        for p in result["promotions"]:
            assert "item_id" in p
            assert "sale_price" in p
            assert "starts" in p
            assert "ends" in p


# ── Stock check ──────────────────────────────────────────────────────────

class TestStockCheck:
    def test_check_stock_valid(self, freshmart):
        result = freshmart.check_stock("FM-001")
        assert result["in_stock"] is True
        assert result["quantity"] > 0

    def test_check_stock_invalid(self, freshmart):
        result = freshmart.check_stock("FAKE")
        assert "error" in result


# ── Rule-based negotiation ───────────────────────────────────────────────

class TestRuleNegotiation:
    def test_no_match_needed_when_cheaper(self, freshmart):
        result = freshmart.negotiate_price("FM-001", "OtherStore", 10.00)
        assert result["response"] == "match_unnecessary"

    def test_match_when_competitor_cheaper(self, freshmart):
        result = freshmart.negotiate_price("FM-001", "OtherStore", 2.00)
        assert result["response"] in ("matched", "counter_offer")
        assert result["negotiation_method"] == "rules"
        final = result.get("final_price", result.get("counter_price"))
        assert final is not None

    def test_negotiate_invalid_item(self, freshmart):
        result = freshmart.negotiate_price("FAKE", "Other", 1.00)
        assert "error" in result


# ── Set negotiation strategy ─────────────────────────────────────────────

class TestSetStrategy:
    def test_set_valid_strategy(self, freshmart):
        freshmart.set_negotiation_strategy("premium")
        result = freshmart.negotiate_price("FM-001", "Other", 2.00)
        assert result["response"] in ("matched", "counter_offer")

    def test_set_invalid_strategy_is_noop(self, freshmart):
        freshmart.set_negotiation_strategy("nonexistent_strategy")


# ── Place order ──────────────────────────────────────────────────────────

class TestPlaceOrder:
    def test_order_valid(self, freshmart):
        result = freshmart.place_order([{"item_id": "FM-001", "quantity": 2}])
        assert result["status"] == "confirmed"
        assert result["order_id"].startswith("ORD-")
        assert result["total"] == 3.49 * 2

    def test_order_invalid_item(self, freshmart):
        result = freshmart.place_order([{"item_id": "FAKE", "quantity": 1}])
        assert any("error" in line for line in result["items"])

    def test_order_multiple_items(self, freshmart):
        result = freshmart.place_order([
            {"item_id": "FM-001", "quantity": 1},
            {"item_id": "FM-002", "quantity": 1},
        ])
        assert result["status"] == "confirmed"
        assert len(result["items"]) == 2


# ── Item text for embeddings ─────────────────────────────────────────────

class TestItemText:
    def test_includes_name_and_category(self):
        item = {"name": "Fuji Apples", "category": "produce",
                "brand": "Valley Farms", "description": "Crisp apples",
                "attributes": {"organic": True, "local": False}}
        text = _item_text(item)
        assert "Fuji Apples" in text
        assert "produce" in text
        assert "organic" in text
        assert "local" not in text  # local is False


# ── Cross-store consistency ──────────────────────────────────────────────

class TestCrossStore:
    def test_all_stores_load(self, freshmart, greengrocer, stylehub):
        assert freshmart.store_id == "freshmart"
        assert greengrocer.store_id == "greengrocer"
        assert stylehub.store_id == "stylehub"

    def test_all_stores_have_items(self, freshmart, greengrocer, stylehub):
        for shop in [freshmart, greengrocer, stylehub]:
            assert len(shop.items) > 5

    def test_overlapping_products(self, freshmart, greengrocer):
        fm_names = {i["name"].replace("Organic ", "").lower()
                    for i in freshmart.data["items"]}
        gg_names = {i["name"].replace("Organic ", "").lower()
                    for i in greengrocer.data["items"]}
        overlap = fm_names & gg_names
        assert len(overlap) > 0, "Expected overlapping products for price comparison"
