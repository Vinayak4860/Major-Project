from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from trained_model import ModelConfig, RadiologyReportModel, count_parameters


def _tensor_bytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


def _fmt_mb(nbytes: int) -> str:
    return f"{nbytes / (1024**2):.2f} MB"


def load_checkpoint(path: Path) -> dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise TypeError(f"Checkpoint must be dict, got {type(ckpt)}")
    return ckpt


def get_state_dict(ckpt: dict[str, Any]) -> dict[str, torch.Tensor]:
    sd = ckpt.get("model_state_dict")
    if sd is None:
        # sometimes the dict itself is a state_dict
        if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            return ckpt  # type: ignore[return-value]
        raise KeyError("No 'model_state_dict' found in checkpoint")
    if not isinstance(sd, dict):
        raise TypeError(f"'model_state_dict' must be dict, got {type(sd)}")
    return sd  # type: ignore[return-value]


def main():
    project_dir = Path(__file__).resolve().parent
    ckpt_path = project_dir / "model_bundle" / "kaggle" / "working" / "outputs" / "best_model.pth"

    print("== Checkpoint file ==")
    print("path:", ckpt_path)
    print("exists:", ckpt_path.exists())
    if not ckpt_path.exists():
        raise SystemExit("Checkpoint file not found at expected path.")

    ckpt = load_checkpoint(ckpt_path)
    print("top keys:", list(ckpt.keys()))
    print("epoch:", ckpt.get("epoch"))
    print("val_loss:", ckpt.get("val_loss"))

    sd = get_state_dict(ckpt)
    print("\n== State dict stats ==")
    print("num tensors:", len(sd))

    total_params = 0
    total_bytes = 0
    non_finite_tensors = []
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        total_params += v.numel()
        total_bytes += _tensor_bytes(v)
        if not torch.isfinite(v).all():
            non_finite_tensors.append(k)

    print("total params (numel):", f"{total_params:,}")
    print("total size:", _fmt_mb(total_bytes))
    print("non-finite tensors:", len(non_finite_tensors))
    if non_finite_tensors:
        print("first few non-finite:", non_finite_tensors[:10])

    print("\n== Signature shapes ==")
    for key in [
        "encoder.pos_embedding",
        "generator.decoder.transformer.wpe.weight",
        "generator.decoder.transformer.wte.weight",
        "generator.cross_attention.in_proj_weight",
        "generator.layer_norm.weight",
    ]:
        t = sd.get(key)
        if t is None:
            print("missing:", key)
        else:
            print(" ", key, tuple(t.shape), t.dtype)

    # Infer cfg from checkpoint where possible
    wpe = sd.get("generator.decoder.transformer.wpe.weight")
    wte = sd.get("generator.decoder.transformer.wte.weight")
    if wpe is None or wte is None:
        raise SystemExit("Missing GPT-2 wpe/wte weights; checkpoint not as expected.")

    inferred_cfg = ModelConfig(
        max_seq_length=int(wpe.shape[0]),
        embed_dim=int(wpe.shape[1]),
        vocab_size=int(wte.shape[0]),
        # layers/heads are fixed by your training script; keep defaults unless you want auto-detect
        num_layers=4,
        num_heads=8,
    )

    print("\n== Instantiate model and STRICT load ==")
    model = RadiologyReportModel(inferred_cfg).to("cpu")
    model_params = count_parameters(model)
    print("model total params:", f"{model_params:,}")

    # strict=True should raise if mismatch; report cleanly
    missing, unexpected = model.load_state_dict(sd, strict=True)
    print("strict load OK")
    print("missing keys:", len(missing))
    print("unexpected keys:", len(unexpected))

    # Quick sanity stats on a few tensors (mean/std)
    print("\n== Quick weight sanity (mean/std) ==")
    sample_keys = [
        "encoder.pos_embedding",
        "encoder.projection.0.weight",
        "generator.decoder.transformer.wte.weight",
        "generator.cross_attention.in_proj_weight",
    ]
    for k in sample_keys:
        t = sd.get(k)
        if t is None:
            continue
        t = t.float()
        print(f"{k}: mean={t.mean().item():.6f} std={t.std().item():.6f} min={t.min().item():.6f} max={t.max().item():.6f}")

    print("\nAll checks passed. The checkpoint is structurally valid and loads strictly into the expected model.")


if __name__ == "__main__":
    main()

