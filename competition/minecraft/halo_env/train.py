"""Halo's environmental GRPO script with the `minecraft` environment registered.

From the repository root, inside the Halo image:

    PYTHONPATH=$PWD:$PWD/competition/minecraft torchrun --nproc_per_node=4 \\
        competition/minecraft/halo_env/train.py competition/minecraft/halo_env/configs/gptoss-20b-minecraft-lora.yaml
"""

import halo_env.registration  # noqa: F401 - registers `minecraft` before the script resolves environment_type
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
