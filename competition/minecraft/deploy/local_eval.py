"""Run the eval on one host: several shards in parallel, each with its own Paper world, sidecar and game service.

    python deploy/local_eval.py --run eval-base --llm-url http://127.0.0.1:8000/v1 --shards 6 \\
        --only portal_frame_drill:3000000:0,portal_frame_drill:3000001:0 --out /tmp/halo-mc-reproduce

It plays the same episodes as `modal_eval.py` with the same agent and writes the same <out>/<run>/summary.json and
episodes.json, with episode logs beside them. It needs Java 21, Node 22 with the sidecar's modules, and Paper 1.21.4
at --paper-jar: `deploy/eval.Dockerfile` holds all three, and `reproduce_eval.sh --backend local` runs this in it.
Without --api-key-env the model is our own vLLM server, asked as Halo's rollouts ask it; with one, an OpenAI-compatible
service such as OpenRouter.
"""

import argparse
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_local = Path(__file__).resolve().parent.parent  # competition/minecraft
sys.path.insert(0, str(_local))

from agent.llm_client import OpenAIChatClient  # noqa: E402 - the repo's code is imported by path
from agent.shard import ShardLayout, build_jobs, play_jobs, write_summary  # noqa: E402
from halo_env.build_dataset import TEST_SEED_OFFSET  # noqa: E402

logger = logging.getLogger(__name__)


def _client(args: argparse.Namespace) -> OpenAIChatClient:
    if not args.api_key_env:  # as Halo's rollouts ask: the level top-level, and the stop a raw gpt-oss server needs
        return OpenAIChatClient(
            base_url=args.llm_url, model=args.model, api_key="unused", temperature=args.temperature, max_tokens=4096,
            reasoning_effort="low",
        )  # fmt: skip
    return OpenAIChatClient(
        base_url=args.llm_url, model=args.model, api_key=os.environ[args.api_key_env], temperature=args.temperature,
        max_tokens=4096, stop=(), extra_body={"reasoning": {"effort": "low"}},
    )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--llm-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="policy", help="the model name the server answers to")
    parser.add_argument("--api-key-env", default="", help="variable holding the key of a hosted service")
    parser.add_argument("--tasks", default="wood_age,stone_age,smelting,iron_age")
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--only", default="", help="task:seed:repeat,... plays just these episodes")
    parser.add_argument("--shards", type=int, default=6)
    parser.add_argument("--max-turns", type=int, default=0, help="replaces every task's turn cap; 0 keeps it")
    parser.add_argument("--history-turns", type=int, default=20)
    parser.add_argument("--keep-last-observations", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--paper-jar", type=Path, default=Path("/opt/paper/paper.jar"))
    parser.add_argument("--server-root", type=Path, default=Path("/tmp/halo-mc-servers"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    jobs = build_jobs(args.tasks, args.seeds, args.repeats, args.only)
    parts = [jobs[index :: args.shards] for index in range(args.shards) if jobs[index :: args.shards]]
    target = args.out / args.run

    def play(index: int) -> list[dict]:
        layout = ShardLayout.numbered(_local, args.server_root, args.paper_jar, index)
        return play_jobs(
            parts[index], target, _client(args), layout, max_turns=args.max_turns or None,
            history_turns=args.history_turns, keep_last_observations=args.keep_last_observations,
        )  # fmt: skip

    with ThreadPoolExecutor(max_workers=len(parts)) as pool:
        rows = [row for part in pool.map(play, range(len(parts))) for row in part]
    write_summary(
        rows, jobs, target,
        model=args.model,
        provider=f"local, {args.llm_url}",
        tasks=sorted({t for t, _, _ in jobs}) if args.only else args.tasks.split(","),
        seeds=sorted({s for _, s, _ in jobs}) if args.only else list(
            range(TEST_SEED_OFFSET, TEST_SEED_OFFSET + args.seeds)),
        repeats=len({r for _, _, r in jobs}) if args.only else args.repeats,
        **({"only": args.only} if args.only else {}),
        **({"max_turns": args.max_turns} if args.max_turns else {}),
        history_turns=args.history_turns,
        keep_last_observations=args.keep_last_observations,
        fresh_world=True,
        temperature=args.temperature,
    )  # fmt: skip


if __name__ == "__main__":
    main()
