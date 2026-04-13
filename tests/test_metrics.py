"""Tests for metrics helpers — cost computation and result analysis."""

import pytest

from agents.metrics import compute_cost, analyze_results
from agents.shop import ShopAgent
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "stores"


class TestComputeCost:
    def test_zero_tokens(self):
        assert compute_cost(0, 0, 0.14, 0.14) == 0.0

    def test_known_values(self):
        cost = compute_cost(1_000_000, 0, 1.0, 0.0)
        assert cost == pytest.approx(1.0)

    def test_both_input_and_output(self):
        cost = compute_cost(500_000, 500_000, 2.0, 4.0)
        assert cost == pytest.approx(1.0 + 2.0)

    def test_typical_pricing(self):
        cost = compute_cost(1000, 500, 0.14, 0.14)
        expected = (1000 * 0.14 / 1_000_000) + (500 * 0.14 / 1_000_000)
        assert cost == pytest.approx(expected)


class TestAnalyzeResults:
    @pytest.fixture
    def shops(self):
        return {
            "freshmart": ShopAgent(DATA_DIR / "freshmart.json"),
            "greengrocer": ShopAgent(DATA_DIR / "greengrocer.json"),
        }

    def test_empty_tool_calls(self, shops):
        result = analyze_results([], shops)
        assert result["stores_queried"] == 0
        assert result["total_savings"] == 0

    def test_search_results_counted(self, shops):
        tool_calls = [{
            "tool": "search_store",
            "args": {"store_id": "freshmart", "query": "apples"},
            "result": {
                "results": [
                    {"item_id": "FM-001", "name": "Fuji Apples",
                     "price": 3.49, "store": "FreshMart"},
                ],
                "total_found": 1,
            },
        }]
        result = analyze_results(tool_calls, shops)
        assert result["stores_queried"] == 1
        assert result["items_found"] == 1
        assert len(result["margins"]) == 1

    def test_cross_store_savings_detected(self, shops):
        tool_calls = [
            {
                "tool": "search_store",
                "args": {"store_id": "freshmart", "query": "apples"},
                "result": {
                    "results": [{"item_id": "FM-001", "name": "Fuji Apples",
                                 "price": 3.49, "store": "FreshMart"}],
                },
            },
            {
                "tool": "search_store",
                "args": {"store_id": "greengrocer", "query": "apples"},
                "result": {
                    "results": [{"item_id": "GG-001", "name": "Fuji Apples",
                                 "price": 5.49, "store": "GreenGrocer"}],
                },
            },
        ]
        result = analyze_results(tool_calls, shops)
        assert result["total_cross_savings"] > 0
        assert len(result["cross_store_savings"]) == 1

    def test_negotiation_savings(self, shops):
        tool_calls = [{
            "tool": "request_price_match",
            "args": {"store_id": "freshmart", "item_id": "FM-001",
                     "competitor_store": "Other", "competitor_price": 2.00},
            "result": {
                "response": "matched",
                "final_price": 2.50,
                "original_price": 3.49,
                "savings": 0.99,
            },
        }]
        result = analyze_results(tool_calls, shops)
        assert result["negotiation_savings"] == 0.99
