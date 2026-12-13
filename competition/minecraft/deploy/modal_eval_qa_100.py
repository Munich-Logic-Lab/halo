"""Evaluate 100 Minecraft Survival QA questions (30 rubric + 70 unseen held-out) on Modal 1x B200.

Usage:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/minecraft/deploy/modal_eval_qa_100.py
"""

import json
import re
from pathlib import Path

import modal

VOLUME_DIR = "/vol"
app = modal.App("halo-mc-qa-100-eval")
volume = modal.Volume.from_name("halo-mc-sft", create_if_missing=False)

image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").env(
    {"HF_HOME": f"{VOLUME_DIR}/hf", "TMPDIR": "/tmp"}
)

_RUN_DIR = (
    Path(__file__).resolve().parent.parent
    / "runs"
    / "sft-knowledge-qa-100__2026-12-11"
)

SYSTEM = (
    "You are a Minecraft Java Edition 1.21.4 survival expert. Answer concisely and accurately about "
    "vanilla survival mechanics, crafting recipes, smelting, tool tiers, mobs, the Nether, and the End."
)

_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of", "in", "on", "at", "for",
    "with", "by", "from", "as", "it", "this", "that", "and", "or", "if", "you", "your", "can", "do",
    "does", "will", "not", "into", "when", "they", "them", "their", "have", "has", "minecraft",
})


def _tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS]


def _token_f1(pred: str, ref: str) -> float:
    p_toks = _tokens(pred)
    r_toks = _tokens(ref)
    if not p_toks or not r_toks:
        return 0.0
    p_set, r_set = set(p_toks), set(r_toks)
    overlap = len(p_set & r_set)
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_set)
    rec = overlap / len(r_set)
    return 2 * prec * rec / (prec + rec)


def _score_rubric(answer: str, item: dict) -> tuple[bool, list[str]]:
    low = answer.lower()
    reasons = []
    for group in item.get("must_contain_any", []):
        if not any(term.lower() in low for term in group):
            reasons.append(f"missing one of {group}")
    for bad in item.get("must_not_contain", []):
        if bad.lower() in low:
            reasons.append(f"contained forbidden {bad!r}")
    for pat in item.get("must_match_all", []):
        if not re.search(pat, low):
            reasons.append(f"did not match /{pat}/")
    for bad_pat in item.get("must_not_match", []):
        if re.search(bad_pat, low):
            reasons.append(f"matched forbidden /{bad_pat}/")
    return len(reasons) == 0, reasons


@app.function(image=image, gpu="B200", volumes={VOLUME_DIR: volume}, timeout=1800)
def run_qa_100(checkpoints: list[str], questions: list[str]) -> dict[str, list[str]]:
    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    results: dict[str, list[str]] = {}
    batch_size = 25
    for ckpt in checkpoints:
        tok = AutoTokenizer.from_pretrained(ckpt)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16, device_map="cuda")
        model.eval()

        answers: list[str] = []
        for start in range(0, len(questions), batch_size):
            chunk = questions[start : start + batch_size]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort="low",
                )
                for q in chunk
            ]
            batch = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                gen = model.generate(
                    **batch,
                    max_new_tokens=180,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            plen = batch["input_ids"].shape[1]
            for idx in range(len(chunk)):
                raw = tok.decode(gen[idx, plen:], skip_special_tokens=False)
                if "<|channel|>final<|message|>" in raw:
                    ans = raw.split("<|channel|>final<|message|>", 1)[1]
                    for stop in ("<|return|>", "<|end|>", "<|endoftext|>"):
                        ans = ans.split(stop, 1)[0]
                else:
                    ans = tok.decode(gen[idx, plen:], skip_special_tokens=True)
                answers.append(ans.strip())
        results[ckpt] = answers
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return results


@app.local_entrypoint()
def main(
    benchmark: str = str(_RUN_DIR / "mc-qa-100.json"),
    out: str = str(_RUN_DIR / "results.json"),
    v2_ckpt: str = "/vol/checkpoints/sft-knowledge-v2/checkpoint-416",
    checkpoints: str = "",
) -> None:
    bench = json.loads(Path(benchmark).read_text(encoding="utf-8"))
    rubric = bench["rubric_30"]
    held_out = bench["held_out_70"]
    all_questions = [r["question"] for r in rubric] + [h["question"] for h in held_out]

    ckpts = (
        [c.strip() for c in checkpoints.split(",") if c.strip()]
        if checkpoints
        else [
            "/vol/checkpoints/sft-v2-merged",
            "/vol/checkpoints/sft-knowledge-v1/checkpoint-180",
            v2_ckpt,
        ]
    )
    raw = run_qa_100.remote(ckpts, all_questions)

    report = {}
    for ckpt in ckpts:
        preds = raw[ckpt]
        rubric_preds = preds[: len(rubric)]
        held_preds = preds[len(rubric) :]

        passed = 0
        misses = []
        for item, pred in zip(rubric, rubric_preds, strict=True):
            ok, reasons = _score_rubric(pred, item)
            if ok:
                passed += 1
            else:
                misses.append({"id": item["id"], "reasons": reasons, "answer": pred[:200]})

        f1s = [_token_f1(pred, item["reference"]) for item, pred in zip(held_out, held_preds, strict=True)]
        mean_f1 = (sum(f1s) / len(f1s)) if f1s else 0.0
        avg_words = (sum(len(p.split()) for p in preds) / len(preds)) if preds else 0.0
        report[ckpt] = {
            "rubric_passed": passed,
            "rubric_total": len(rubric),
            "rubric_pct": round(100.0 * passed / len(rubric), 1) if rubric else 0.0,
            "held_out_70_f1": round(mean_f1, 4) if f1s else None,
            "avg_words": round(avg_words, 1),
            "misses": misses,
        }
        print(
            f"\n=== {ckpt} ===\n"
            f"  Rubric 30:    {passed}/{len(rubric)} ({report[ckpt]['rubric_pct']}%)\n"
            f"  Held-out 70:  mean token F1 = {mean_f1:.4f}\n"
            f"  Avg length:   {avg_words:.1f} words\n"
            f"  Misses ({len(misses)}): {[m['id'] for m in misses]}"
        )

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": report, "raw": raw}, indent=2), encoding="utf-8")
    print(f"\nSaved full 100-QA results -> {out_path}")
