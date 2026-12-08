"""Halo's environmental GRPO script with the `minecraft` environment registered.

From the repository root, inside the Halo image:

    PYTHONPATH=$PWD:$PWD/competition/minecraft torchrun --nproc_per_node=4 \\
        competition/minecraft/halo_env/train.py competition/minecraft/halo_env/configs/gptoss-20b-minecraft-lora.yaml
"""

import halo_env.registration  # noqa: F401 - registers `minecraft` before the script resolves environment_type
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo import environmental


def _append_step_summary_callback(environmental) -> None:
    """Add PerStepTrainSummary to the environmental script's callback roster.

    Transformers emits the train-summary metrics (``train_steps_per_second``,
    ``train_samples_per_second``, ``train_runtime``, ``train_loss``) only in the
    end-of-training summary, so their W&B panels stay empty while the run is
    live. The callback in ``halo_env.step_summary_metrics`` logs them at every
    step instead. ``reorder_integration_callbacks_last`` runs after the trainer
    is built, so this callback's ``on_log`` always precedes the W&B relay.
    """
    from halo_env.step_summary_metrics import PerStepTrainSummary

    original = environmental.configure_balancing_and_build_callbacks

    def build_callbacks_with_step_summary(args, training_config, model, context, **kwargs):
        callbacks = original(args, training_config, model, context, **kwargs)
        samples_per_step = (
            training_config.per_device_train_batch_size * training_config.gradient_accumulation_steps
        )
        callbacks.append(
            PerStepTrainSummary(samples_per_step=samples_per_step, steps_total=training_config.max_steps)
        )
        return callbacks

    environmental.configure_balancing_and_build_callbacks = build_callbacks_with_step_summary


_append_step_summary_callback(environmental)

if __name__ == "__main__":
    with_distributed_teardown(environmental.main)()
