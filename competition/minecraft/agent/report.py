"""Build a self-contained HTML run browser from the agent's episode logs.

    PYTHONPATH=competition/minecraft python3 -m agent.report \\
        --run gpt-oss-20b=/tmp/mc-baseline --run qwen3-4b=/tmp/mc-qwen --out /tmp/runs.html

Each `--run label=dir` reads every `*.steps.jsonl` the agent wrote into `dir`. The page lists the episodes ranked by
objective, marks the best one per task and label, and opens any episode as a turn-by-turn timeline. A video next to
a steps log, named `<stem>.mp4` or `<episode_id>.mp4` (as agent.record writes it), is embedded. Standard library only.
"""

import argparse
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Minecraft runs</title>
<style>
:root{--bg:#fafaf7;--fg:#1d1d1b;--muted:#6b6b66;--card:#fff;--line:#e4e4dd;--ok:#2e7d32;--bad:#c62828;--hi:#fff6d6}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--fg:#ececea;--muted:#9a9a94;--card:#1d1d1b;--line:#33332f;
--ok:#81c784;--bad:#ef9a9a;--hi:#3a3420}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
header{padding:16px;border-bottom:1px solid var(--line)}h1{margin:0;font-size:18px}
.wrap{display:grid;grid-template-columns:minmax(300px,420px) 1fr;min-height:calc(100vh - 60px)}
@media (max-width:800px){.wrap{grid-template-columns:1fr}}
nav{border-right:1px solid var(--line);overflow:auto;max-height:calc(100vh - 60px)}
nav .filters{padding:8px 16px;display:flex;gap:8px;flex-wrap:wrap}
select{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:4px}
.ep{padding:8px 16px;border-top:1px solid var(--line);cursor:pointer}.ep:hover{background:var(--hi)}
.ep.sel{background:var(--hi)}.ep b{font-weight:600}.ep small{color:var(--muted)}
.best{font-size:11px;border:1px solid var(--ok);color:var(--ok);border-radius:4px;padding:0 4px;margin-left:6px}
main{padding:16px;overflow:auto;max-height:calc(100vh - 60px)}
.turn{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 12px;margin:0 0 8px}
.turn .head{display:flex;gap:8px;align-items:baseline;flex-wrap:wrap}.ok{color:var(--ok)}.bad{color:var(--bad)}
code,pre{font-family:ui-monospace,monospace;font-size:12px}pre{white-space:pre-wrap;margin:6px 0 0}
details summary{cursor:pointer;color:var(--muted);font-size:12px}video{max-width:100%;border-radius:8px}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin-top:4px}
.bar i{display:block;height:100%;background:var(--ok)}
</style>
<header><h1>Minecraft runs</h1></header>
<div class="wrap"><nav><div class="filters"><select id="label"></select><select id="task"></select></div>
<div id="list"></div></nav><main id="detail"><p>Pick an episode.</p></main></div>
<script>
const EPISODES = __DATA__;
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'})[c]);
function options (el, values) { el.innerHTML = ['all', ...values].map(v => `<option>${esc(v)}</option>`).join('') }
options($('label'), [...new Set(EPISODES.map(e => e.label))]);
options($('task'), [...new Set(EPISODES.map(e => e.task))]);
function render () {
  const label = $('label').value, task = $('task').value;
  const shown = EPISODES.filter(e => (label === 'all' || e.label === label) && (task === 'all' || e.task === task));
  $('list').innerHTML = shown.map(e => `<div class="ep" data-i="${e.index}"><b>${esc(e.task)}</b> seed ${e.seed}` +
    `${e.best ? '<span class="best">best</span>' : ''}<br><small>${esc(e.label)} · objective ` +
    `${e.objective.toFixed(2)} · ${e.turns} turns · ${e.root_reached ? 'solved' : 'not solved'} · deaths ` +
    `${e.deaths}</small><div class="bar"><i style="width:${Math.round(e.objective * 100)}%"></i></div></div>`).join('');
  for (const el of document.querySelectorAll('.ep')) el.onclick = () => show(+el.dataset.i);
}
function show (index) {
  const e = EPISODES[index];
  for (const el of document.querySelectorAll('.ep')) el.classList.toggle('sel', +el.dataset.i === index);
  const video = e.video ? `<video src="${esc(e.video)}" controls preload="metadata"></video>` : '';
  const turns = e.steps.map(s => `<div class="turn"><div class="head"><b>turn ${s.turn}</b>` +
    `<code>${esc(s.tool || 'no tool')}(${esc(JSON.stringify(s.args ?? {}))})</code>` +
    `<span class="${s.ok ? 'ok' : 'bad'}">${esc(s.result)}</span><small>objective ${s.objective.toFixed(2)}</small>` +
    `</div>${s.note ? `<small>${esc(s.note)}</small>` : ''}` +
    (s.reasoning ? `<details><summary>reasoning</summary><pre>${esc(s.reasoning)}</pre></details>` : '') +
    `<details><summary>observation</summary><pre>${esc(s.observation)}</pre></details></div>`).join('');
  $('detail').innerHTML = `<h2>${esc(e.task)} · seed ${e.seed} · ${esc(e.label)}</h2><p>objective ` +
    `${e.objective.toFixed(2)}, milestones: ${esc(e.milestones.join(', ') || 'none')}, false claims ` +
    `${e.false_claims}, invalid actions ${e.invalid_actions}, deaths ${e.deaths}</p>${video}${turns}`;
}
$('label').onchange = $('task').onchange = render;
render();
const firstBest = EPISODES.find(e => e.best); if (firstBest) show(firstBest.index);
</script></html>
"""


def load_episode(path: Path, label: str, page_dir: Path) -> dict | None:
    """Read one steps log into the page's episode record; None for an empty log. A video's path is relative to
    `page_dir`, where the page is written."""
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        return None
    score = records[-1]["score"]
    # The recorder names a video by episode id; a video named after the log's stem wins.
    video = path.with_name(path.name.removesuffix(".steps.jsonl") + ".mp4")
    for folder in (path.parent, path.parent.parent):  # agent.record may write into the log folder or its parent
        if not video.exists():
            video = folder / f"{records[0]['episode_id']}.mp4"
    return {
        "label": label,
        "task": records[0]["task"],
        "seed": records[0]["seed"],
        "objective": float(score["objective"]),
        "root_reached": bool(score["root_reached"]),
        "milestones": score["milestones_reached"],
        "false_claims": score["false_claims"],
        "invalid_actions": score["invalid_actions"],
        "deaths": score["deaths"],
        "turns": records[-1]["turn"],
        "video": os.path.relpath(video, page_dir) if video.exists() else None,
        "steps": [
            {
                "turn": record["turn"],
                "tool": record["tool"],
                "args": record["args"],
                "ok": record["action_valid"] and record["observation_text"].startswith("last action: ok"),
                "result": (record["observation_text"].splitlines() or [""])[0].removeprefix("last action: "),
                "objective": float(record["objective"]),
                "note": record["note"],
                "reasoning": record["reasoning"],
                "observation": record["observation_text"],
            }
            for record in records
        ],
    }


def build_page(runs: list[tuple[str, Path]], page_dir: Path) -> tuple[str, list[dict]]:
    """Return the page and its episodes, ranked by objective, the best per (label, task) marked."""
    episodes = [
        episode
        for label, directory in runs
        for path in sorted(directory.glob("*.steps.jsonl"))
        if (episode := load_episode(path, label, page_dir)) is not None
    ]
    episodes.sort(key=lambda e: (-e["objective"], e["turns"]))
    seen = set()
    for index, episode in enumerate(episodes):
        episode["index"] = index
        episode["best"] = (episode["label"], episode["task"]) not in seen
        seen.add((episode["label"], episode["task"]))
    return _PAGE.replace("__DATA__", json.dumps(episodes).replace("</", "<\\/")), episodes


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=DIR", help="a labelled log folder")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    runs = []
    for spec in args.run:
        label, sep, directory = spec.partition("=")
        if not sep or not Path(directory).is_dir():
            parser.error(f"--run takes LABEL=DIR with an existing folder, got {spec!r}")
        runs.append((label, Path(directory)))
    page, episodes = build_page(runs, args.out.resolve().parent)
    args.out.write_text(page, encoding="utf-8")
    logger.info("%d episodes from %d runs -> %s", len(episodes), len(runs), args.out)


if __name__ == "__main__":
    main()
