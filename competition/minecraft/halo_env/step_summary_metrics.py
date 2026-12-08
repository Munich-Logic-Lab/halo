"""HF's train-summary metrics, logged at every optimizer step instead of once at the end.

Transformers emits ``train_steps_per_second``, ``train_samples_per_second``,
``train_runtime`` and ``train_loss`` a single time, in the end-of-training
summary dict. A line chart cannot render one point, so the W&B panels for these
names stay empty while the run is live. This callback computes the same metrics
at every log and writes them into the passing log dict, so each panel shows a
curve. HF's own end-of-run summary lands after the last step and closes it.

What each metric means for one optimizer step of environmental GRPO:
- ``train_steps_per_second``: 1 / the wall seconds the step took. Wall time
  holds the rollout wait plus the backward, so the value rides episode length.
- ``train_samples_per_second``: training rows consumed per second. One step
  consumes ``per_device_train_batch_size x gradient_accumulation_steps`` rows
  (24 here: 3 prompts x 8 generations).
- ``train_runtime``: wall seconds since training began, as HF's summary means it.
- ``train_loss``: the running mean of the step losses, as HF's summary means it.
"""

import time

from transformers import TrainerCallback


class PerStepTrainSummary(TrainerCallback):
    """Log the train-summary metrics at each training log; other dicts pass through."""

    def __init__(self, samples_per_step: int):
        self.samples_per_step = samples_per_step
        self._train_started: float | None = None
        self._last_step_end: float | None = None
        self._step_seconds = 0.0
        self._loss_sum = 0.0
        self._loss_count = 0

    def on_train_begin(self, args, state, control, **kwargs):
        self._train_started = time.perf_counter()
        self._last_step_end = self._train_started

    def on_step_end(self, args, state, control, **kwargs):
        now = time.perf_counter()
        if self._last_step_end is not None:
            self._step_seconds = now - self._last_step_end
        self._last_step_end = now
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        # Training dicts carry ``loss``; eval and save dicts pass through untouched.
        if not isinstance(logs, dict) or "loss" not in logs:
            return control
        if self._train_started is None:
            return control
        now = time.perf_counter()
        logs["train_runtime"] = now - self._train_started
        if self._step_seconds > 0:
            logs["train_steps_per_second"] = 1.0 / self._step_seconds
            logs["train_samples_per_second"] = self.samples_per_step / self._step_seconds
        self._loss_sum += float(logs["loss"])
        self._loss_count += 1
        logs["train_loss"] = self._loss_sum / self._loss_count
        return control
