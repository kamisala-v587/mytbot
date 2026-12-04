"""bpv4cdx Stage B configs (`bpv4cdx Stage B 开发文档 v1.md`, sections 2 and 7).

prefix = [demo_start] + Z_demo(128, frozen Stage A-AE encoder, cached) + [demo_end]
         + [obs_start] + 3 x (<vision_start> + 64 current image tokens + <vision_end>) + [obs_end]
All of it goes straight into the frozen Qwen (main branch, no fusion module); the Action Expert is randomly
initialised and sees the whole prefix (expert_visibility="full") or only the current image tokens ("obs_only").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.BPV4BPEn.configuration_bpv4_bpen import BPV4GroupedSchedulerConfig
from lerobot.policies.q35.configuration_q35 import Q35Config

BPV4CDX_B = "bpv4cdx_b"
CAMERAS = ["observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist"]


@DatasetConfig.register_subclass(BPV4CDX_B)
@dataclass
class BPV4CDXBDatasetConfig(DatasetConfig):
    """One item = one (query episode j, demo episode i) pair x `queries_per_item` time steps of j."""

    _canonical_type: ClassVar[str] = BPV4CDX_B
    action_mode: str = "delta"
    max_state_dim: int = 32
    max_action_dim: int = 32
    qwen3_5_processor_path: str = ""

    # pairing index (BPV4CDXB.pairs) and its data root; Z_demo cache dir of one frozen delivery (BPV4CDXB.zdemo_cache)
    index: str = ""
    data_root: str = ""
    zdemo_dir: str = ""
    camera_keys: list[str] = field(default_factory=lambda: list(CAMERAS))
    image_size: int = 224

    split: str = "train"  # train / val (anchor split of the index) / all
    queries_per_item: int = 4  # time steps per pair, one per time stratum
    # probability that a batch slot is filled with a contrast group (same anchor, every goal) instead of one pair;
    # implemented by the dataset's train sampler, which yields the group members consecutively
    contrast_prob: float = 0.5
    # small subsets (B-1): only these query episodes ("repo|episode"), and / or fixed (query, demo) pairs
    query_whitelist: list[str] = field(default_factory=list)
    fixed_pairs: list[list[str]] = field(default_factory=list)
    # all query time steps 0, 1, ... instead of stratified random ones (single-pair overfitting)
    all_frames: bool = False
    # dtype of obs.pixel_values handed from the loader workers to the trainer: "bfloat16" halves the transfer; the
    # model casts pixels to the ViT dtype (bf16) first anyway, so the ViT input is bit-identical (main-path dataset)
    pixel_transfer_dtype: str = "float32"
    # demo input of an item: "zdemo" = cached Z_demo (`demo.z`); "p5" = the demo's AE-3 P5 record (`demo.feats`,
    # `demo.time`, `demo.camera_valid`) for online encoding by a trainable demo encoder (B-4); demo_cache_dir = the
    # P5 cache in `rel` layout (main-path dataset)
    demo_features: str = "zdemo"
    demo_cache_dir: str = ""
    # main-path dataset: current-observation ViT tokens of every frame (`<dir>/<rel>/epXXXXX.npy`, [T, 3 slots, tokens,
    # D] bf16 bits as int16, BPV4CDXB.build_obs_cache) instead of decoding video; the model skips the frozen ViT.
    # Only valid while the ViT is frozen and the images are not augmented
    obs_cache_dir: str = ""
    # main-path dataset: max |decoded frame pts - requested time| (s); a frame that cannot be decoded or lies
    # farther away is logged with its repo / episode / camera and the item is redrawn
    video_tolerance_s: float = 0.5

    # candidate_set: P1 branch index (BPV4CDXB.pairs); same_task: main path, bucket index (BPV4CDXB.pairs_pretrain),
    # demo drawn from the query's (repo, description text) bucket of the same split
    pairing: str = "candidate_set"
    array_store: str = ""
    # same_task: share of demos drawn from the other arm of the bucket (falls back to any demo when there is none)
    cross_arm_prob: float = 0.5
    load_threads: int = 32
    max_buckets: int = 0  # smoke tests: only the first N buckets
    # same_task: training-time G9 monitor (matched / blank / cross-arm on held-out queries) at every checkpoint save
    heldout_monitor: bool = True
    monitor_queries: int = 128  # held-out query episodes (cap)
    monitor_frames: int = 2  # keyframes per episode; Zhenji Phase A uses 30

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.split not in {"train", "val", "all"}:
            raise ValueError("split must be train, val or all")
        if self.pairing not in {"candidate_set", "same_task"}:
            raise ValueError("pairing must be candidate_set or same_task")
        if not 0.0 <= self.contrast_prob <= 1.0:
            raise ValueError("contrast_prob must be in [0, 1]")
        if not self.index or not self.zdemo_dir or not self.qwen3_5_processor_path:
            raise ValueError("dataset.index, dataset.zdemo_dir and dataset.qwen3_5_processor_path must be set")


@PreTrainedConfig.register_subclass(BPV4CDX_B)
@dataclass
class BPV4CDXBConfig(Q35Config):
    _canonical_type: ClassVar[str] = BPV4CDX_B

    # frozen Stage A-AE delivery (StageA_AE_frozen/<step>); demo_start / demo_end are taken from it
    frozen_encoder: str = ""
    num_demo_tokens: int = 128
    # [obs_start] / [obs_end] around the current images (learnable); False: no observation marker tokens
    obs_marker_tokens: bool = True
    # full: the Action Expert sees the whole prefix; obs_only: only the 3 x 66 current-image tokens
    expert_visibility: str = "full"
    # 0: main branch (direct concatenation). >0: bidirectional cross-attention fusion layer (side branch F-X)
    fusion_layers: int = 0
    # video: demo-conditioned; none: no demo tokens (blank-trained control)
    demo_input: str = "video"
    use_state: bool = True
    state_drop_prob: float = 0.0
    # one batched attention call per ViT layer when all images have the same patch count (BPV4CDXB/vit_batched.py)
    vit_batched_attention: bool = False
    # B-3: start from a B-2 checkpoint (`<pretrained_model>` dir, loaded before the LoRA injection) and add LoRA to
    # the last qwen_lora_layers Qwen decoder layers (0 = off); original Qwen weights stay frozen (BPV4CDXB/lora_b3.py)
    init_from: str = ""
    qwen_lora_layers: int = 0
    # explicit decoder layer indices for the LoRA (overrides qwen_lora_layers when non-empty; the last layer gets only
    # k_proj / v_proj, the rest of it is never read by the Action Expert)
    qwen_lora_layer_ids: list[int] = field(default_factory=list)
    # B-4: keep training the LoRA (False freezes it), and train the demo encoder (Q-Former + embeddings + projector of
    # the frozen delivery) on online Z_demo from P5 features (needs dataset.demo_features="p5"); ViT stays frozen
    qwen_lora_trainable: bool = True
    demo_encoder_trainable: bool = False
    demo_encoder_lr: float = 1e-5
    # end of the cosine decay of the demo encoder group (None: scheduler_decay_lr / optimizer_lr of its peak)
    demo_encoder_decay_lr: float | None = None
    qwen_lora_rank: int = 16
    qwen_lora_alpha: float = 32.0
    # train every Qwen language-model weight (embeddings, all decoder layers, final norm); the ViT stays frozen.
    # Own parameter group at vlm_lr (None = act_expert_lr); off keeps the frozen-Qwen (+ LoRA) setups unchanged
    vlm_trainable: bool = False
    vlm_lr: float | None = None
    vlm_decay_lr: float | None = None  # end of the vlm group's cosine decay (None: same ratio as the other groups)
    # with vlm_trainable: keep the Qwen language model in fp32 (master weights) while autocast computes in bf16.
    # None = only when launched with `accelerate launch --mixed_precision=bf16` (B200 B-5); runs without mixed
    # precision keep the bf16 weights
    vlm_fp32_master: bool | None = None

    new_modules_lr: float = 1e-4
    act_expert_lr: float = 1e-4

    preflight_memory_check: bool = True
    preflight_memory_limit_frac: float = 0.9

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.expert_visibility not in {"full", "obs_only"}:
            raise ValueError("expert_visibility must be full or obs_only")
        if self.demo_input not in {"video", "none"}:
            raise ValueError("demo_input must be video or none")
        if self.fusion_layers:
            raise NotImplementedError("the fusion layer (side branch F-X) is not implemented yet; use fusion_layers=0")

    def get_scheduler_preset(self) -> BPV4GroupedSchedulerConfig:
        return BPV4GroupedSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )
