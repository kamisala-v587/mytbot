#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from lerobot.utils.utils import format_big_number

LOSS_LOG_PREFIX_COLUMNS = ("step", "timestamp", "epochs")
_LOSS_LOG_LOSS_ORDER = (
    "loss",
    "loss_action",
    "loss_query",
    "loss_align",
    "loss_align_w",
    "loss_video",
    "loss_gen",
    "loss_3d",
)
_LOSS_LOG_TIME_ORDER = (
    "update_s",
    "dataloading_s",
    "time_3d_teacher_forward_s",
)


def loss_log_columns(metric_keys) -> tuple[str, ...]:
    """loss.log 列顺序：总 loss，其余 loss，更新时间和数据时间，再是 step 与其余指标。列名不变。"""
    keys = list(metric_keys)
    present = set(keys)
    loss_keys = [key for key in _LOSS_LOG_LOSS_ORDER if key in present]
    loss_keys.extend(key for key in keys if key.startswith("loss_") and key not in loss_keys)
    time_keys = [key for key in _LOSS_LOG_TIME_ORDER if key in present]
    time_keys.extend(
        key
        for key in keys
        if key.endswith("_s") and key not in loss_keys and key not in time_keys
    )
    used = set(loss_keys) | set(time_keys)
    rest = [key for key in keys if key not in used]
    return (*loss_keys, *time_keys, *LOSS_LOG_PREFIX_COLUMNS, *rest)


def format_time(seconds):
                """Format seconds into hours:minutes:seconds"""
                if seconds < 0 or seconds == float('inf'):
                    return "N/A"
                hours = int(seconds // 3600)
                minutes = int((seconds % 3600) // 60)
                secs = int(seconds % 60)
                return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class AverageMeter:
    """
    Computes and stores the average and current value
    Adapted from https://github.com/pytorch/examples/blob/main/imagenet/main.py
    """

    def __init__(self, name: str, fmt: str = ":f"):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0.0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = "{name}:{avg" + self.fmt + "}"
        return fmtstr.format(**self.__dict__)


class MetricsTracker:
    """
    A helper class to track and log metrics over time.

    Usage pattern:

    ```python
    # initialize, potentially with non-zero initial step (e.g. if resuming run)
    metrics = {"loss": AverageMeter("loss", ":.3f")}
    train_metrics = MetricsTracker(cfg, dataset, metrics, initial_step=step)

    # update metrics derived from step (samples, episodes, epochs) at each training step
    train_metrics.step()

    # update various metrics
    loss = policy.forward(batch)
    train_metrics.loss = loss

    # display current metrics
    logging.info(train_metrics)

    # export for wandb
    wandb.log(train_metrics.to_dict())

    # reset averages after logging
    train_metrics.reset_averages()
    ```
    """

    __keys__ = [
        "_batch_size",
        "_num_frames",
        "_avg_samples_per_ep",
        "metrics",
        "steps",
        "samples",
        "episodes",
        "epochs",
        "accelerator",
    ]

    def __init__(
        self,
        batch_size: int,
        num_frames: int,
        num_episodes: int,
        metrics: dict[str, AverageMeter],
        initial_step: int = 0,
        accelerator: Callable | None = None,
    ):
        self.__dict__.update(dict.fromkeys(self.__keys__))
        self._batch_size = batch_size
        self._num_frames = num_frames
        self._avg_samples_per_ep = num_frames / num_episodes
        self.metrics = metrics

        self.steps = initial_step
        # A sample is an (observation,action) pair, where observation and action
        # can be on multiple timestamps. In a batch, we have `batch_size` number of samples.
        self.samples = self.steps * self._batch_size
        self.episodes = self.samples / self._avg_samples_per_ep
        self.epochs = self.samples / self._num_frames
        self.accelerator = accelerator

    def __getattr__(self, name: str) -> int | dict[str, AverageMeter] | AverageMeter | Any:
        if name in self.__dict__:
            return self.__dict__[name]
        elif name in self.metrics:
            return self.metrics[name]
        else:
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self.__dict__:
            super().__setattr__(name, value)
        elif name in self.metrics:
            self.metrics[name].update(value)
        else:
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    def step(self) -> None:
        """
        Updates metrics that depend on 'step' for one step.
        """
        self.steps += 1
        # _batch_size is already the effective batch size (per-process batch * num_processes)
        # when initialized with effective_batch_size in distributed training
        self.samples += self._batch_size
        self.episodes = self.samples / self._avg_samples_per_ep
        self.epochs = self.samples / self._num_frames

    def __str__(self) -> str:
        display_list = [
            f"step:{format_big_number(self.steps, precision=1)}",
            # number of samples seen during training
            f"sample:{format_big_number(self.samples)}",
            # number of episodes seen during training
            f"episode:{format_big_number(self.episodes)}",
            # number of time all unique samples are seen
            f"epoch:{self.epochs:.2f}",
            *[str(m) for m in self.metrics.values()],
        ]
        return " | ".join(display_list)

    def to_postfix(self, use_avg: bool = False) -> dict[str, str]:
        """Compact metrics for tqdm progress bar."""
        value = lambda m: m.avg if use_avg else m.val
        postfix = {
            "epch": f"{self.epochs:.2f}",
        }
        for _name, meter in self.metrics.items():
            fmt_spec = meter.fmt[1:] if meter.fmt.startswith(":") else meter.fmt
            postfix[meter.name] = format(value(meter), fmt_spec)
        return postfix

    def to_dict(self, use_avg: bool = True) -> dict[str, int | float]:
        """
        Returns the current metric values (or averages if `use_avg=True`) as a dict.
        """
        return {
            "steps": self.steps,
            "samples": self.samples,
            "episodes": self.episodes,
            "epochs": self.epochs,
            **{k: m.avg if use_avg else m.val for k, m in self.metrics.items()},
        }

    def reset_averages(self) -> None:
        """Resets average meters."""
        for m in self.metrics.values():
            m.reset()


def append_loss_log(log_file: Path, tracker: MetricsTracker) -> None:
    """Append one CSV row to loss.log at each log_freq step."""
    stats = tracker.to_dict(use_avg=True)
    columns = loss_log_columns(tracker.metrics.keys())
    header = ",".join(columns)

    if log_file.exists():
        with log_file.open(encoding="utf-8") as f:
            existing_header = f.readline().strip()
        if existing_header and existing_header != header:
            log_file = log_file.with_name(f"{log_file.stem}_parts{log_file.suffix}")
    if not log_file.exists():
        log_file.write_text(f"{header}\n", encoding="utf-8")

    row_values = []
    for key in columns:
        if key == "step":
            row_values.append(str(int(stats["steps"])))
        elif key == "timestamp":
            row_values.append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        elif key == "epochs":
            row_values.append(f"{stats['epochs']:.6f}")
        else:
            row_values.append(f"{stats[key]:.6f}")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(",".join(row_values) + "\n")
        f.flush()
