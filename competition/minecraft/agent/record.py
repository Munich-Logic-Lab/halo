"""Record every live episode's viewer to an MP4 while the agent plays, for the run browser.

    ~/venvs/recorder/bin/python competition/minecraft/agent/record.py \\
        --sidecar http://localhost:8780 --out /tmp/mc-baseline --fps 2

It polls the Mineflayer sidecar's /overview.json, opens each live episode's viewer in headless Chromium, saves a
frame every 1/fps seconds, and when the episode ends encodes `<out>/<episode_id>.mp4`. It needs Playwright with
Chromium and imageio-ffmpeg, which live in their own venv, not in the Halo image.
"""

import argparse
import asyncio
import contextlib
import json
import logging
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import imageio_ffmpeg
from playwright.async_api import async_playwright

logger = logging.getLogger(__name__)

VIEW_SIZE = {"width": 854, "height": 480}
VIEWER_WARMUP_S = 6  # the viewer streams chunks for a few seconds before the first useful frame


def _live_episodes(sidecar: str) -> dict[str, int]:
    """Episode id to viewer port for every live episode that has a viewer."""
    with urllib.request.urlopen(f"{sidecar.rstrip('/')}/overview.json", timeout=10) as response:
        episodes = json.loads(response.read())
    return {e["id"]: e["viewer_port"] for e in episodes if e["viewer_port"] is not None}


async def _record(browser, url: str, frames: Path, fps: float, stop: asyncio.Event) -> int:
    page = await browser.new_page(viewport=VIEW_SIZE)
    await page.goto(url)
    await asyncio.sleep(VIEWER_WARMUP_S)
    count = 0
    while not stop.is_set():
        await page.screenshot(path=frames / f"{count:06d}.jpg", type="jpeg", quality=80)
        count += 1
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=1 / fps)
    await page.close()
    return count


def _encode(frames: Path, fps: float, target: Path) -> None:
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(frames / "%06d.jpg"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "scale=854:-2",
            str(target),
        ],
        check=True,
    )


async def watch(sidecar: str, out: Path, fps: float, poll_s: float) -> None:
    host = urlparse(sidecar).hostname
    out.mkdir(parents=True, exist_ok=True)
    recordings: dict[str, tuple[asyncio.Event, asyncio.Task, Path]] = {}
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(args=["--use-gl=swiftshader", "--enable-webgl"])
        while True:
            try:
                live = await asyncio.to_thread(_live_episodes, sidecar)
            except OSError as error:
                logger.warning("sidecar unreachable: %s", error)
                live = {}
            for episode_id, port in live.items():
                if episode_id not in recordings:
                    frames = Path(tempfile.mkdtemp(prefix=f"mc-{episode_id[:8]}-"))
                    stop = asyncio.Event()
                    task = asyncio.create_task(_record(browser, f"http://{host}:{port}", frames, fps, stop))
                    recordings[episode_id] = (stop, task, frames)
                    logger.info("recording %s from port %d", episode_id, port)
            for episode_id in [e for e in recordings if e not in live]:
                stop, task, frames = recordings.pop(episode_id)
                stop.set()
                count = await task
                if count:
                    target = out / f"{episode_id}.mp4"
                    await asyncio.to_thread(_encode, frames, fps, target)
                    logger.info("saved %s (%d frames)", target, count)
                shutil.rmtree(frames, ignore_errors=True)
            await asyncio.sleep(poll_s)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sidecar", default="http://localhost:8780")
    parser.add_argument("--out", required=True, type=Path, help="folder for <episode_id>.mp4, usually the log folder")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--poll", type=float, default=2.0, help="seconds between checks for new or ended episodes")
    args = parser.parse_args()
    asyncio.run(watch(args.sidecar, args.out, args.fps, args.poll))


if __name__ == "__main__":
    main()
