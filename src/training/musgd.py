from torch import nn


def build_musgd(
    model: nn.Module,
    *,
    lr: float,
    momentum: float = 0.9,
    weight_decay: float = 1e-4,
    nesterov: bool = True,
):
    from ultralytics.optim.muon import MuSGD

    hybrid, plain_decay, plain_no_decay = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.rsplit(".", 1)[-1] == "bias" or param.ndim < 2:
            plain_no_decay.append(param)
        elif param.ndim in (2, 4):
            hybrid.append(param)
        else:
            plain_decay.append(param)

    groups = [
        {"params": params, "use_muon": use_muon, "weight_decay": decay}
        for params, use_muon, decay in [
            (hybrid, True, weight_decay),
            (plain_decay, False, weight_decay),
            (plain_no_decay, False, 0.0),
        ]
        if params
    ]
    return MuSGD(
        groups, lr=lr, momentum=momentum, nesterov=nesterov,
        muon=0.2, sgd=1.0,
    )