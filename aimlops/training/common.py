# Author: Rajib Dash
"""Training utilities shared by all stages."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable

import torch
from torch import nn

from ..agents.prompt_constructor import build_context, to_text
from ..data import Batch, FrameSource, GridSpec
from ..models.baseline_dl_isac import BASELINES
from ..models.llm_isac_backbone import LLMISAC

# Disjoint seed ranges: training, pre-training and evaluation frames never overlap.
TRAIN_SEED, PRETRAIN_SEED, EVAL_SEED = 1_000_000, 500_000_000, 900_000_000


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(name: str, spec: GridSpec, model_config: dict) -> nn.Module:
    return LLMISAC(spec, **model_config) if name == "llm_isac" else BASELINES[name](spec)


def prompt_for(source: FrameSource, batch: Batch) -> tuple[str, tuple[float, float]]:
    context = build_context(source.env, batch.raw["telemetry"])
    objectives = context["objectives"]
    return to_text(context), (objectives["alpha_comm"], objectives["alpha_sense"])


def predict(model: nn.Module, source: FrameSource, batch: Batch) -> dict[str, torch.Tensor]:
    prompt, weights = prompt_for(source, batch)
    return model(batch.cube, batch.equalized, batch.snr_db, prompt, weights)


def joint_loss(out: dict, batch: Batch, weights: dict) -> tuple[torch.Tensor, dict[str, float]]:
    """Eq. (18): L1 on range and velocity plus cross-entropy, and L1 on the auxiliary outputs."""
    terms = {}
    if "range" in out:
        l1 = {k: (out[k] - v).abs().mean() for k, v in batch.targets.items()}
        terms["range"] = weights["range"] * l1["range"]
        terms["velocity"] = weights["velocity"] * l1["velocity"]
        terms["aux"] = weights["aux"] * (l1["aoa"] + l1["gain"])
    if "logits" in out:
        mask = batch.labels >= 0
        terms["comm"] = weights["comm"] * nn.functional.cross_entropy(out["logits"][mask],
                                                                      batch.labels[mask])
    total = sum(terms.values())
    return total, {"loss": float(total.detach()),
                   **{k: float(v.detach()) for k, v in terms.items()}}


def optimize(model: nn.Module, step_loss: Callable[[int], tuple[torch.Tensor, dict]], steps: int,
             lr: float, label: str) -> list[dict]:
    """AdamW with warm-up and cosine decay. Returns the logged history."""
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    warmup = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / steps))))
    history, start = [], time.time()
    model.train()
    for step in range(steps):
        loss, logs = step_loss(step)
        if not torch.isfinite(loss):
            raise RuntimeError(f"{label}: loss became {loss.item()} at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        schedule.step()
        if step % max(1, steps // 10) == 0 or step == steps - 1:
            history.append({"step": step, **logs})
            detail = "  ".join(f"{k} {v:.4f}" for k, v in logs.items())
            print(f"[{label}] {step + 1}/{steps}  {detail}  ({time.time() - start:.0f}s)",
                  flush=True)
    model.eval()
    return history


def trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Everything except the frozen LLM weights, which are re-loaded from their source."""
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad and n.startswith("llm.")}
    return {k: v for k, v in model.state_dict().items() if k not in frozen}


def save_checkpoint(path: Path, model: nn.Module, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": trainable_state(model), "meta": meta}, path)


def load_checkpoint(path: Path, model: nn.Module) -> dict:
    data = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(data["state"], strict=False)
    not_frozen = [k for k in missing if not k.startswith("llm.") or k.endswith((".a", ".b"))]
    if unexpected or not_frozen:
        raise RuntimeError(f"{path} does not match the model: missing {not_frozen}, "
                           f"unexpected {unexpected}")
    return data["meta"]
