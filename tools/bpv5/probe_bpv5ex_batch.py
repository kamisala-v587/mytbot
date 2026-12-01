"""One-GPU BPV5EX microbatch probe. Loads the model once, then times forward+backward+Adam."""

from __future__ import annotations

import gc
import time
import traceback

import torch
from accelerate.utils import send_to_device

from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.policies.factory import make_policy
from lerobot.utils.jsonc import materialize_config_file


def main() -> None:
    import draccus

    path = materialize_config_file("/vla/workspace/my_tbot/configs/bpv5/bpv5ex_pretrain.jsonc")
    cfg = draccus.parse(config_class=TrainPipelineConfig, config_path=str(path), args=[])
    cfg.dataset.dist_loading = False
    cfg.dataset.repo_ids = ["agibot/task_512"]
    cfg.dataset.sources = ["agibot"]
    cfg.dataset.num_workers = 0
    cfg.policy.device = "cuda:0"
    cfg.policy.pretrained_path = None
    print("building dataset", flush=True)
    dataset, _ = make_dataset(cfg)
    print(f"dataset items={len(dataset)}", flush=True)
    n_items = min(8, len(dataset))
    items = [dataset[i] for i in range(n_items)]
    print(f"fetched {len(items)} items image={cfg.dataset.image_size}", flush=True)
    print("building policy", flush=True)
    policy = make_policy(cfg.policy)
    policy.train()
    opt = torch.optim.AdamW(policy.get_optim_params(), lr=5e-5, betas=(0.9, 0.95))
    sizes = [2, 4, 6, 8]
    sizes = [s for s in sizes if s <= len(items)]
    for batch_size in sizes:
        batch = dataset.collate_fn(items[:batch_size])
        batch = send_to_device(batch, torch.device("cuda:0"), non_blocking=True)
        try:
            opt.zero_grad(set_to_none=True)
            loss, logs = policy(batch)
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss, logs = policy(batch)
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / (1024**3)
            print(
                f"OK batch={batch_size} step_s={dt:.2f} samples_per_s={batch_size / dt:.2f} "
                f"peak_gb={peak:.1f} loss={float(loss.detach()):.4f} "
                f"action={logs['loss_action']:.4f} query={logs['loss_query']:.4f}",
                flush=True,
            )
        except RuntimeError as exc:
            print(f"FAIL batch={batch_size} {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            opt.zero_grad(set_to_none=True)
            del batch
            gc.collect()
            torch.cuda.empty_cache()
            break
        del batch
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
