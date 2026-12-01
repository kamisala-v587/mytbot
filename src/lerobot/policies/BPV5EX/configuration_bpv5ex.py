"""BPV5EX train config.

Pretrain: query-slot cross-entropy on the demonstration encoder, plus a 32-D
flow loss. The user prefix has no instruction text. Query slots are a second
forward and are not read by the action expert.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.BPV5StageB.configuration_bpv5stageb_v2 import (
    BPV5StageBV2Config,
    BPV5StageBV2DatasetConfig,
)

BPV5EX = "bpv5ex"
QUERY_LEN = 96
ACTION32_STATS = "/vla/workspace/my_tbot/norm_stats_bpv5_pt/bpv5ex_action32"


@DatasetConfig.register_subclass(BPV5EX)
@dataclass
class BPV5EXDatasetConfig(BPV5StageBV2DatasetConfig):
    _canonical_type: ClassVar[str] = BPV5EX

    action32_stats_root: str = ACTION32_STATS


@PreTrainedConfig.register_subclass(BPV5EX)
@dataclass
class BPV5EXConfig(BPV5StageBV2Config):
    _canonical_type: ClassVar[str] = BPV5EX

    query_len: int = QUERY_LEN
    query_lr: float = 5e-5
    query_loss_weight: float = 1.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if int(self.query_len) != QUERY_LEN:
            raise ValueError(f"query_len is {QUERY_LEN}")
        if float(self.query_loss_weight) < 0:
            raise ValueError("query_loss_weight must be >= 0")
        if int(self.max_action_dim) != 32 or int(self.max_state_dim) != 32:
            raise ValueError("BPV5EX action and state width are 32")
