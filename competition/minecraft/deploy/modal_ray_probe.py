"""Does Halo's Ray actor pool start on Modal?

The HF Jobs smoke stopped at the pool: the raylet died with EAGAIN, then Ray
workers hung "during start" and never registered. This probe runs the same
shape of pool on Modal without a GPU, so a failure here costs cents.

    modal run competition/minecraft/deploy/modal_ray_probe.py

It prints the process limits, the Ray process view, the pool start, and then a
second sweep ten seconds later. The sweep shows whether the worker processes
live and whether they registered with the raylet.
"""

import subprocess

import modal

CAMPAIGN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper"
ACTORS = 128

app = modal.App("halo-mc-ray-probe")

# halo:hopper is the campaign image's trainer base: the same ray and Halo
# trainer stack, pulled anonymously from ECR Public. (ghcr.io/chrissiwaffler/
# halo-mc-campaign:smoke needs registry credentials, which the campaign run
# uses; the CPU probe only needs the trainer env.) No add_python here: the
# image's own interpreter must stay first on PATH, or ray and halo would be
# missing from the function's view.
image = (
    modal.Image.from_registry(CAMPAIGN_IMAGE)
    .pip_install("modal==1.6.2")  # the runner imports this inside the container
    .entrypoint([])
    .env({"HF_HOME": "/root/.cache/huggingface"})
)


def _limits() -> str:
    """The process limits and the Ray view, from inside the container."""
    parts = []
    for cmd in (
        "bash -lc 'ulimit -u; nproc; cat /proc/self/limits | grep -i processes'",
        "bash -lc 'cat /sys/fs/cgroup/pids.max /sys/fs/cgroup/pids.current 2>/dev/null || echo no-cgroup-pids'",
        "bash -lc 'pids=$(ls /tmp/ray/session_latest/logs/*.log 2>/dev/null | wc -l); echo ray-log-files=$pids'",
        "bash -lc \"ps -eLf | wc -l\"",
    ):
        try:
            out = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
            parts.append(f"$ {cmd}\n{out.stdout.strip()}{out.stderr.strip()}")
        except subprocess.TimeoutExpired:
            parts.append(f"$ {cmd}\nTIMEOUT")
    return "\n".join(parts)


def _ray_probe() -> str:
    """Add nested Ray actors in one function. Returns the pool log."""
    import logging
    import os
    import threading
    import time

    import ray

    logging.basicConfig(level=logging.INFO)
    log = []

    def emit(msg):
        log.append(msg)
        print(msg, flush=True)

    emit(f"cpu_count={os.cpu_count()}")
    emit(f"ray={ray.__version__}")

    @ray.remote(max_restarts=-1)
    class ProbeActor:
        def __init__(self, index: int):
            self.index = index

        def ping(self) -> int:
            return self.index

    @ray.remote
    class Watcher:
        def sweep(self) -> str:
            return _limits()

    ray.init(
        ignore_reinit_error=True,
        include_dashboard=False,
        num_cpus=8,
        logging_level=logging.INFO,
        log_to_driver=True,
    )
    emit("ray.init ok")
    watcher = Watcher.remote()
    emit("sweep at start:\n" + ray.get(watcher.sweep.remote()))

    started = time.time()
    actors = [ProbeActor.remote(i) for i in range(ACTORS)]
    emit(f"created {len(actors)} actor handles in {time.time() - started:.1f}s")

    def background_sweep():
        time.sleep(10)
        try:
            emit("sweep after 10s:\n" + ray.get(watcher.sweep.remote(), timeout=60))
        except Exception as exc:  # the watcher is itself a Ray actor and can die with the node
            emit(f"sweep after 10s failed: {type(exc).__name__}: {exc}")

    threading.Thread(target=background_sweep, daemon=True).start()

    try:
        values = ray.get([a.ping.remote() for a in actors], timeout=600)
        emit(f"ALL {len(values)} ACTORS RESPONDED in {time.time() - started:.1f}s")
    except Exception as exc:
        emit(f"ACTOR CALL FAILED: {type(exc).__name__}: {exc}")
    emit("sweep at end:\n" + _limits())
    return "\n".join(log)


@app.function(image=image, cpu=16, memory=32768, timeout=1800)
def probe() -> str:
    return _ray_probe() + "\n\n===== limits =====\n" + _limits()


@app.local_entrypoint()
def main():
    print(probe.remote())
