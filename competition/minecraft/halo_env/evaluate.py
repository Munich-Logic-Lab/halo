"""Halo's environment eval script with the `minecraft` environment registered; it takes eval_env.py's arguments.

    PYTHONPATH=$PWD:$PWD/competition/minecraft python competition/minecraft/halo_env/evaluate.py \\
        --env_type minecraft --dataset <dataset dir> --split test --context_fields task seed \\
        --env_kwargs '{"service_url": "http://localhost:8765"}' \\
        --base_url http://localhost:8000/v1 --model <served model> --num_examples 0
"""

import halo_env.registration  # noqa: F401 - registers `minecraft` before the script resolves --env_type
from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
