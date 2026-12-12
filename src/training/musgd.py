"""MuSGD parameter groups for the shared trainer and standalone runs."""

from collections.abc import Iterable

from torch import nn


def build_musgd(
    model: nn.Module,
    *,
    lr: float,
    momentum: float = 0.9,
    weight_decay: float = 1e-4,
    nesterov: bool = True,
    param_groups: Iterable[dict] | None = None,
):
    """Keep adapter learning rates and give both YOLO26m classification towers 3x LR."""
    try:
        from ultralytics.optim.muon import MuSGD
    except ImportError as exc:
        raise ImportError(
            "MuSGD requires ultralytics.optim.muon. Run uv sync --group train --group yolo."
        ) from exc

    if param_groups is None:
        param_groups = [{"params": model.parameters()}]
    names = {param: name for name, param in model.named_parameters()}
    groups = []
    for group in param_groups:
        options = {key: value for key, value in group.items() if key != "params"}
        base_lr = options.get("lr", lr)
        decay = options.get("weight_decay", weight_decay)
        buckets = {}
        for param in group["params"]:
            if not param.requires_grad:
                continue
            name = names[param]
            # The local head names both O2M and O2O classification towers class_layers.
            rate = base_lr * 3 if "class_layers" in name.split(".") else base_lr
            no_decay = param.ndim < 2 or name.rsplit(".", 1)[-1] == "bias"
            use_muon = param.ndim in (2, 4) and not no_decay
            key = (rate, use_muon, 0.0 if no_decay else decay)
            buckets.setdefault(key, []).append(param)
        for (rate, use_muon, group_decay), params in buckets.items():
            groups.append({
                **options,
                "params": params,
                "lr": rate,
                "use_muon": use_muon,
                "weight_decay": group_decay,
            })

    return MuSGD(
        groups, lr=lr, momentum=momentum, nesterov=nesterov, muon=0.2, sgd=1.0,
    )
