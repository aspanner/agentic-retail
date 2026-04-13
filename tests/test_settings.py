"""Tests for config settings and startup validation."""

from unittest.mock import patch

import pytest


class TestCheckSettings:
    def test_all_present(self):
        with patch.dict("os.environ", {
            "LLM_BASE_URL": "http://example.com",
            "QWEN3_API_KEY": "key1",
            "DEEPSEEK_API_KEY": "key2",
            "LLAMA_SCOUT_API_KEY": "key3",
            "EMBEDDING_API_KEY": "key4",
        }):
            import importlib
            import config.settings as settings
            importlib.reload(settings)
            missing = settings.check_settings()
            assert missing == []

    def test_missing_keys_reported(self):
        with patch.dict("os.environ", {
            "LLM_BASE_URL": "http://example.com",
            "QWEN3_API_KEY": "",
            "DEEPSEEK_API_KEY": "key2",
            "LLAMA_SCOUT_API_KEY": "",
            "EMBEDDING_API_KEY": "key4",
        }):
            import importlib
            import config.settings as settings
            importlib.reload(settings)
            missing = settings.check_settings()
            assert "QWEN3_API_KEY" in missing
            assert "LLAMA_SCOUT_API_KEY" in missing
            assert "DEEPSEEK_API_KEY" not in missing
