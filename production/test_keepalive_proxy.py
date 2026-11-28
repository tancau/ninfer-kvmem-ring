from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).with_name("keepalive_proxy.py")
SPEC = importlib.util.spec_from_file_location("keepalive_proxy", MODULE_PATH)
assert SPEC and SPEC.loader
proxy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(proxy)


class RewriteTests(unittest.TestCase):
    def setUp(self) -> None:
        proxy.THINK_BUDGET_CAP = 0
        proxy.REASONING_EFFORT = ""
        proxy.PRESENCE_PENALTY = 0.0
        proxy.FREQUENCY_PENALTY = 0.0

    def rewrite(self, payload: dict, path: str = "/v1/chat/completions") -> dict:
        body, _ = proxy.rewrite_body(json.dumps(payload).encode(), path)
        return json.loads(body)

    def test_openai_effort_uses_one_canonical_field(self) -> None:
        proxy.REASONING_EFFORT = "low"
        result = self.rewrite({"messages": []})
        self.assertEqual(result["reasoning_effort"], "low")
        self.assertNotIn("effort", result.get("output_config", {}))

    def test_anthropic_effort_uses_one_canonical_field(self) -> None:
        proxy.REASONING_EFFORT = "low"
        result = self.rewrite({"messages": []}, "/v1/messages")
        self.assertEqual(result["output_config"]["effort"], "low")
        self.assertNotIn("reasoning_effort", result)

    def test_explicit_client_effort_is_preserved(self) -> None:
        proxy.REASONING_EFFORT = "low"
        result = self.rewrite({"messages": [], "reasoning_effort": "high"})
        self.assertEqual(result["reasoning_effort"], "high")

    def test_disabled_thinking_removes_conflicting_effort(self) -> None:
        result = self.rewrite(
            {"messages": [], "enable_thinking": False, "reasoning_effort": "low"},
            "/v1/chat/completions",
        )
        self.assertNotIn("reasoning_effort", result)

    def test_anthropic_disabled_thinking_removes_nested_effort(self) -> None:
        result = self.rewrite(
            {"messages": [], "thinking": {"type": "disabled"}, "output_config": {"effort": "low"}},
            "/v1/messages",
        )
        self.assertNotIn("effort", result.get("output_config", {}))

    def test_penalty_defaults_fill_zero_but_preserve_nonzero(self) -> None:
        proxy.PRESENCE_PENALTY = 0.8
        proxy.FREQUENCY_PENALTY = 0.2
        result = self.rewrite(
            {"messages": [], "presence_penalty": 0, "frequency_penalty": 1.1}
        )
        self.assertEqual(result["presence_penalty"], 0.8)
        self.assertEqual(result["frequency_penalty"], 1.1)

    def test_budget_cap_applies_only_without_named_effort(self) -> None:
        proxy.THINK_BUDGET_CAP = 8192
        capped = self.rewrite({"messages": [], "thinking_budget": 24576})
        self.assertEqual(capped["thinking_budget"], 8192)
        named = self.rewrite({"messages": [], "reasoning_effort": "high", "thinking_budget": 24576})
        self.assertEqual(named["thinking_budget"], 24576)

    def test_invalid_json_is_forwarded_unchanged(self) -> None:
        body = b"not-json"
        result, note = proxy.rewrite_body(body, "/v1/chat/completions")
        self.assertEqual(result, body)
        self.assertIsNone(note)


if __name__ == "__main__":
    unittest.main()
