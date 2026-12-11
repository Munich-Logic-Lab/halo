"""Unit tests for the survival Minecraft QA filter and SFT dataset mixer."""

import json
import tempfile
import unittest
from pathlib import Path

from halo_env.build_knowledge_sft import (
    CURATED_SURVIVAL_QA,
    build_knowledge_rows,
    is_clean_survival_qa,
    mix_with_gameplay,
)


class KnowledgeSftTests(unittest.TestCase):
    def test_filter_keeps_survival_and_rejects_trivia_and_noise(self) -> None:
        self.assertTrue(
            is_clean_survival_qa(
                "How do you craft an iron pickaxe in Minecraft?",
                "Combine 3 iron ingots and 2 sticks at a crafting table to craft an iron pickaxe.",
            )
        )
        self.assertFalse(
            is_clean_survival_qa(
                "How do you use the element constructor in Education Edition?",
                "Adjust the protons, neutrons, and electrons sliders in the element constructor.",
            )
        )
        self.assertFalse(
            is_clean_survival_qa(
                "What changed in Java Edition 1.13-pre5 for iron ore?",
                "Block IDs were renamed in the flattening update for Java Edition 1.13-pre5.",
            )
        )
        self.assertFalse(
            is_clean_survival_qa(
                "What is the primary reason for a cow's movement?",
                "A cow moves primarily due to its search for food in the overworld.",
            )
        )

    def test_build_and_mix_preserves_schema_and_keeps_gameplay_row_last(self) -> None:
        hydrus = [
            (
                "How do you smelt raw iron into iron ingots?",
                "Place raw iron and fuel such as coal or wooden planks in a furnace to smelt iron ingots.",
            ),
            (
                "What is the element constructor?",
                "An Education Edition block that creates elements from protons, neutrons, and electrons.",
            ),
        ]
        aiwensile = [
            (
                "How do you light a Nether portal?",
                "Use flint and steel on the inside bottom obsidian block of a 2x3 Nether portal frame.",
            ),
        ]
        qa_rows, stats = build_knowledge_rows(hydrus, aiwensile, max_hf_rows=10, curated_repeats=1)
        self.assertEqual(stats["hydrus_matched"], 1)
        self.assertEqual(stats["aiwensile_matched"], 1)
        self.assertEqual(stats["total_qa_rows"], len(CURATED_SURVIVAL_QA) + 2)
        for row in qa_rows:
            self.assertEqual(row["tools"], "[]")
            self.assertEqual(row["reasoning_effort"], "low")
            self.assertEqual(row["task"], "minecraft_qa")
            self.assertEqual(row["seed"], -1)
            self.assertEqual([m["role"] for m in row["prompt"]], ["system", "user", "assistant"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            game_dir = root / "game"
            game_dir.mkdir()
            gameplay_rows = [
                {
                    "prompt": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": f"turn {i}"},
                        {
                            "role": "assistant",
                            "content": "mine oak_log",
                            "tool_calls": [
                                {"id": f"c{i}", "type": "function", "function": {"name": "mine", "arguments": "{}"}}
                            ],
                        },
                    ],
                    "tools": "[]",
                    "reasoning_effort": "low",
                    "task": "iron_age",
                    "seed": i,
                    "episode_id": f"ep{i}",
                    "step": 0,
                }
                for i in range(9)
            ]
            (game_dir / "train.jsonl").write_text("\n".join(json.dumps(r) for r in gameplay_rows) + "\n")
            (game_dir / "test.jsonl").write_text(json.dumps(gameplay_rows[0]) + "\n")

            out_dir = root / "mixed"
            mix_stats = mix_with_gameplay(game_dir, qa_rows, qa_ratio=0.25, out_dir=out_dir)
            self.assertEqual(mix_stats["gameplay_train_rows"], 9)
            self.assertEqual(mix_stats["qa_rows_added"], 3)
            mixed = [json.loads(line) for line in (out_dir / "train.jsonl").read_text().splitlines()]
            self.assertEqual(len(mixed), 12)
            # Last row must remain a gameplay tool-calling row so sft_row_check.py passes.
            self.assertEqual(mixed[-1]["task"], "iron_age")
            self.assertIn("tool_calls", mixed[-1]["prompt"][-1])


if __name__ == "__main__":
    unittest.main()
