"""BPV5EX: demonstration Q-Former in front of the Wall-OSS 4B VLM.

Pretrain trains the demonstration encoder with a query-slot cross-entropy.
Post-train freezes that encoder and trains the action expert. The action width
is 32, filled from each source's joints and gripper (see ``action32``).
"""

from .action32 import WIDTH, pack, spec_for
from .qformer import SplitDemoQFormer
from .segments import query_segment_mask, user_segment_mask

__all__ = [
    "WIDTH",
    "SplitDemoQFormer",
    "pack",
    "query_segment_mask",
    "spec_for",
    "user_segment_mask",
]
