"""Tests for pack_sessions: secrets, email addresses and blobs are masked, the rest is kept, a cut drops later entries."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import pack_sessions


def _masked(text: str) -> str:
    return pack_sessions.mask_text(text, Counter())


class MaskTextTests(unittest.TestCase):
    def test_masks_provider_tokens(self):
        tokens = [
            "sk-or-v1-" + "0a" * 32,
            "hf_" + "Ab1" * 12,
            "ghp_" + "x9" * 18,
            "AKIA" + "ABCDEFGH" + "12345678",
            "ak-" + "q1" * 11,
            "eyJ" + "a" * 12 + ".eyJ" + "b" * 12 + "." + "c" * 12,
        ]
        for token in tokens:
            with self.subTest(prefix=token[:4]):
                self.assertNotIn(token, _masked(f"the value {token} here"))

    def test_masks_assigned_secrets_and_keeps_tokenizer_settings(self):
        key = "3f9a" * 10
        masked = _masked(f'WANDB_API_KEY={key} pad_token: "<|endoftext|>" max_tokens: 4096 eos_token_id: 200002')
        self.assertNotIn(key, masked)
        for kept in ('pad_token: "<|endoftext|>"', "max_tokens: 4096", "eos_token_id: 200002"):
            self.assertIn(kept, masked)

    def test_masks_email_and_keeps_git_remote(self):
        masked = _masked("write to jane.doe@example.org; remote git@github.com:org/repo.git")
        self.assertNotIn("jane.doe", masked)
        self.assertIn("git@github.com:org/repo.git", masked)

    def test_removes_blobs_and_data_urls(self):
        self.assertTrue(_masked("iVBORw0KGgo" + "A" * 2000).startswith("[blob removed"))
        self.assertNotIn("A" * 300, _masked("see data:image/png;base64," + "A" * 300 + " end"))


class MaskFindingsTests(unittest.TestCase):
    def test_masks_a_secret_that_several_findings_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            secret = "0f3c" * 9
            log = Path(tmp) / "s.jsonl"
            log.write_text("".join(json.dumps({"id": secret, "n": n}) + "\n" for n in range(2)))

            pack_sessions.mask_findings([{"DetectorName": "Example", "Raw": secret}] * 2, Path(tmp))

            text = log.read_text()
            self.assertNotIn(secret, text)
            self.assertEqual([json.loads(line)["n"] for line in text.splitlines()], [0, 1])

    def test_refuses_a_secret_no_file_holds(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "s.jsonl").write_text('{"a": 1}\n')
            with self.assertRaises(RuntimeError):
                pack_sessions.mask_findings([{"DetectorName": "Example", "Raw": "not-in-any-file"}], Path(tmp))


class SaveMaskedCopiesTests(unittest.TestCase):
    def test_cut_drops_later_and_unstamped_entries_and_keeps_subagents(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / "s1.jsonl"
            entries = [
                {
                    "timestamp": "2026-12-05T10:00:00Z",
                    "type": "user",
                    "message": {"content": "to jane.doe@example.org"},
                },
                {"timestamp": "2026-12-06T18:00:00Z", "type": "user", "message": {"content": "unrelated"}},
                {"type": "summary", "summary": "unrelated"},
            ]
            session.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
            subagent = Path(tmp) / "s1" / "subagents" / "agent-a.jsonl"
            subagent.parent.mkdir(parents=True)
            subagent.write_text(json.dumps({"timestamp": "2026-12-05T11:00:00Z", "type": "assistant"}) + "\n")
            root = Path(tmp) / "out"

            index, _ = pack_sessions.save_masked_copies([session], {session.resolve(): "2026-12-06"}, root)

            kept = (root / "sessions" / "other" / "s1.jsonl").read_text().splitlines()
            self.assertEqual(len(kept), 1)
            self.assertIn("[email]", kept[0])
            self.assertNotIn("unrelated", kept[0])
            self.assertEqual(
                [entry["file"] for entry in index],
                ["sessions/other/s1.jsonl", "sessions/other/s1/subagents/agent-a.jsonl"],
            )


if __name__ == "__main__":
    unittest.main()
