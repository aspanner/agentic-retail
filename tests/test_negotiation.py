"""Tests for the autonomous multi-turn negotiation engine."""

import json
from unittest.mock import MagicMock, patch

import pytest

from agents.negotiation import run_negotiation, _parse_json, _extract_thinking


class TestParseJson:
    def test_plain_json(self):
        result = _parse_json('{"action": "offer", "price": 5.0}')
        assert result["action"] == "offer"
        assert result["price"] == 5.0

    def test_json_with_thinking(self):
        raw = '<think>some reasoning</think>{"action": "accept", "price": 3.0}'
        result = _parse_json(raw)
        assert result["action"] == "accept"

    def test_json_with_code_fences(self):
        raw = '```json\n{"action": "counter", "price": 4.0}\n```'
        result = _parse_json(raw)
        assert result["action"] == "counter"

    def test_invalid_json_returns_empty(self):
        result = _parse_json("not json at all")
        assert result == {}


class TestExtractThinking:
    def test_with_thinking_tags(self):
        thinking, cleaned = _extract_thinking(
            "<think>My reasoning</think>The visible response")
        assert "My reasoning" in thinking
        assert "The visible response" in cleaned
        assert "<think>" not in cleaned

    def test_without_thinking_tags(self):
        thinking, cleaned = _extract_thinking("No thinking here")
        assert thinking == ""
        assert cleaned == "No thinking here"


class TestRunNegotiation:
    @pytest.fixture
    def item(self):
        return {
            "name": "Fuji Apples",
            "category": "produce",
            "price": 3.49,
            "cost": 2.09,
            "stock_quantity": 200,
        }

    @pytest.fixture
    def buyer_profile(self):
        return {
            "name": "Alice",
            "general": {"price_sensitivity": 0.7},
        }

    @pytest.fixture
    def strategy(self):
        return {
            "approach": "competitive",
            "personality": "Match aggressively.",
            "sweeteners": ["free_delivery"],
        }

    def _mock_client(self, responses):
        """Create a mock OpenAI client that returns the given JSON responses."""
        client = MagicMock()
        side_effects = []
        for r in responses:
            msg = MagicMock()
            msg.content = json.dumps(r)
            msg.choices = [MagicMock()]
            msg.choices[0].message.content = json.dumps(r)
            resp = MagicMock()
            resp.choices = [msg.choices[0]]
            side_effects.append(resp)
        client.chat.completions.create = MagicMock(side_effect=side_effects)
        return client

    def test_buyer_accepts(self, item, buyer_profile, strategy):
        buyer_client = self._mock_client([
            {"action": "offer", "price": 2.50, "message": "Can you do $2.50?"},
            {"action": "accept", "price": 2.80, "message": "Deal!"},
        ])
        shop_client = self._mock_client([
            {"action": "counter", "price": 2.80, "sweeteners": [],
             "message": "Best I can do is $2.80"},
        ])

        result = run_negotiation(
            item=item, store_name="FreshMart",
            store_strategy=strategy,
            category_margins={"produce": 0.40},
            competitor_store="GreenGrocer",
            competitor_price=2.99,
            buyer_profile=buyer_profile,
            buyer_client=buyer_client, buyer_model="test-model",
            shop_client=shop_client, shop_model="test-model",
            max_rounds=6,
        )

        assert result["outcome"] == "buyer_accepted"
        assert result["deal_reached"] is True
        assert result["final_price"] == 2.80
        assert len(result["transcript"]) > 0

    def test_buyer_walks_away(self, item, buyer_profile, strategy):
        buyer_client = self._mock_client([
            {"action": "walk_away", "price": 2.99, "message": "Too expensive!"},
        ])
        shop_client = self._mock_client([])

        result = run_negotiation(
            item=item, store_name="FreshMart",
            store_strategy=strategy,
            category_margins={"produce": 0.40},
            competitor_store="GreenGrocer",
            competitor_price=2.99,
            buyer_profile=buyer_profile,
            buyer_client=buyer_client, buyer_model="test-model",
            shop_client=shop_client, shop_model="test-model",
            max_rounds=6,
        )

        assert result["outcome"] == "buyer_walked_away"
        assert result["deal_reached"] is False

    def test_result_contains_prompts(self, item, buyer_profile, strategy):
        buyer_client = self._mock_client([
            {"action": "walk_away", "price": 2.99, "message": "Bye"},
        ])
        shop_client = self._mock_client([])

        result = run_negotiation(
            item=item, store_name="FreshMart",
            store_strategy=strategy,
            category_margins={"produce": 0.40},
            competitor_store="GreenGrocer",
            competitor_price=2.99,
            buyer_profile=buyer_profile,
            buyer_client=buyer_client, buyer_model="test-model",
            shop_client=shop_client, shop_model="test-model",
        )

        assert "buyer_system_prompt" in result
        assert "shop_system_prompt" in result
        assert "Alice" in result["buyer_system_prompt"]
        assert "FreshMart" in result["shop_system_prompt"]
