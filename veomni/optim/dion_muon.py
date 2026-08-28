"""Open-dLLM adapter for the archived effective-muon Dion Muon optimizer."""

from dataclasses import dataclass
import importlib
import sys
import types
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn


_MUON_PROJECTION_MODULES = frozenset(
    {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
)
_ARCHIVED_DION_PACKAGE = "third_party.archived_dion.dion"
_ARCHIVED_TRITON_MODULE = f"{_ARCHIVED_DION_PACKAGE}.newton_schulz_triton"


@dataclass
class DionMuonParameterGroups:
    param_groups: List[Dict[str, Any]]
    muon_names: Tuple[str, ...]
    adamw_names: Tuple[str, ...]
    trainable_tensor_count: int
    trainable_numel: int
    muon_tensor_count: int
    muon_numel: int
    adamw_tensor_count: int
    adamw_numel: int


def _parameter_aliases(model: nn.Module) -> Dict[int, List[Tuple[str, nn.Module, str, nn.Parameter]]]:
    modules = dict(model.named_modules())
    aliases: Dict[int, List[Tuple[str, nn.Module, str, nn.Parameter]]] = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        if not parameter.requires_grad:
            continue
        module_path, _, local_name = name.rpartition(".")
        module = modules[module_path]
        aliases.setdefault(id(parameter), []).append((name, module, local_name, parameter))
    return aliases


def _is_muon_projection(
    parameter: nn.Parameter,
    aliases: List[Tuple[str, nn.Module, str, nn.Parameter]],
) -> bool:
    if parameter.ndim != 2:
        return False

    for name, module, local_name, _ in aliases:
        module_name = name.rsplit(".", 1)[0].rsplit(".", 1)[-1]
        if isinstance(module, nn.Embedding) or module_name in {"embed_tokens", "lm_head"}:
            return False
        if local_name == "bias" or name.endswith(".bias"):
            return False

    return any(
        isinstance(module, nn.Linear)
        and local_name == "weight"
        and name.rsplit(".", 1)[0].rsplit(".", 1)[-1] in _MUON_PROJECTION_MODULES
        for name, module, local_name, _ in aliases
    )


def build_dion_muon_parameter_groups(model: nn.Module) -> DionMuonParameterGroups:
    """Classify every unique trainable parameter into exactly one optimizer group."""
    aliases = _parameter_aliases(model)
    trainable = {id(parameter): parameter for parameter in model.parameters() if parameter.requires_grad}
    if set(aliases) != set(trainable):
        missing = set(trainable).difference(aliases)
        extra = set(aliases).difference(trainable)
        raise AssertionError(f"Parameter alias coverage mismatch: {len(missing)=}, {len(extra)=}")

    muon_params: List[nn.Parameter] = []
    adamw_params: List[nn.Parameter] = []
    muon_names: List[str] = []
    adamw_names: List[str] = []

    for parameter_id, parameter in trainable.items():
        parameter_aliases = aliases[parameter_id]
        canonical_name = sorted(alias[0] for alias in parameter_aliases)[0]
        if _is_muon_projection(parameter, parameter_aliases):
            muon_params.append(parameter)
            muon_names.append(canonical_name)
        else:
            adamw_params.append(parameter)
            adamw_names.append(canonical_name)

    muon_ids = {id(parameter) for parameter in muon_params}
    adamw_ids = {id(parameter) for parameter in adamw_params}
    if muon_ids.intersection(adamw_ids):
        raise AssertionError("Dion Muon and AdamW fallback groups overlap.")
    if muon_ids.union(adamw_ids) != set(trainable):
        raise AssertionError("Optimizer groups do not cover every trainable parameter exactly once.")
    if len(muon_ids) != len(muon_params) or len(adamw_ids) != len(adamw_params):
        raise AssertionError("Duplicate parameter found in optimizer groups.")
    frozen_ids = {id(parameter) for parameter in model.parameters() if not parameter.requires_grad}
    if frozen_ids.intersection(muon_ids.union(adamw_ids)):
        raise AssertionError("Frozen parameter found in optimizer groups.")
    if not muon_params:
        raise ValueError("No eligible Qwen attention/MLP projection matrices were found for Dion Muon.")
    if not adamw_params:
        raise ValueError("No AdamW fallback parameters were found for Dion Muon.")

    return DionMuonParameterGroups(
        param_groups=[
            {"params": muon_params, "algorithm": "muon", "group_name": "muon"},
            {"params": adamw_params, "algorithm": "adamw", "group_name": "adamw_fallback"},
        ],
        muon_names=tuple(sorted(muon_names)),
        adamw_names=tuple(sorted(adamw_names)),
        trainable_tensor_count=len(trainable),
        trainable_numel=sum(parameter.numel() for parameter in trainable.values()),
        muon_tensor_count=len(muon_params),
        muon_numel=sum(parameter.numel() for parameter in muon_params),
        adamw_tensor_count=len(adamw_params),
        adamw_numel=sum(parameter.numel() for parameter in adamw_params),
    )


def _load_archived_muon(use_triton: bool):
    if use_triton:
        raise RuntimeError("Archived Dion Triton backend is GPU_PENDING and is not enabled by this adapter.")

    if _ARCHIVED_TRITON_MODULE not in sys.modules:
        triton_stub = types.ModuleType(_ARCHIVED_TRITON_MODULE)

        def _triton_disabled(*args, **kwargs):
            raise RuntimeError("Archived Dion Triton backend is disabled; use the canonical Jordan backend.")

        triton_stub.newton_schulz_triton = _triton_disabled
        sys.modules[_ARCHIVED_TRITON_MODULE] = triton_stub

    package = importlib.import_module(_ARCHIVED_DION_PACKAGE)
    return package.Muon


def build_dion_muon_optimizer(
    model: nn.Module,
    lr: float = 1e-3,
    momentum: float = 0.95,
    betas: Tuple[float, float] = (0.9, 0.99),
    eps: float = 1e-8,
    weight_decay: float = 1e-4,
    nesterov: bool = True,
    adjust_lr: str = "rms_norm",
    adamw_lr_scale: float = 1.0,
    backend: str = "jordan",
    use_triton: bool = False,
    distributed_mesh: Optional[Any] = None,
):
    """Build one archived Dion ``Muon`` instance with explicit AdamW fallback groups."""
    grouping = build_dion_muon_parameter_groups(model)

    try:
        from torch.distributed.tensor import DTensor
    except ImportError:  # pragma: no cover - supported PyTorch versions expose DTensor
        DTensor = ()
    if distributed_mesh is None and any(
        isinstance(parameter, DTensor) for parameter in model.parameters() if parameter.requires_grad
    ):
        raise RuntimeError("Dion Muon FSDP2/DTensor requires an explicit 1-D DeviceMesh; GPU_PENDING.")
    if distributed_mesh is None and dist.is_available() and dist.is_initialized():
        distributed_mesh = dist.group.WORLD

    BaseMuon = _load_archived_muon(use_triton=use_triton)
    muon_module = __import__(BaseMuon.__module__, fromlist=["*"])

    # Use per-tensor AdamW fallback for mixed-precision parameters.
    def _adamw_compat_async(
        X,
        G,
        M,
        V,
        lr,
        beta1,
        beta2,
        weight_decay,
        step,
        epsilon,
    ):
        bias_correction1 = 1.0 - beta1 ** step
        bias_correction2_sqrt = (1.0 - beta2 ** step) ** 0.5

        for param, grad, momentum, variance in zip(X, G, M, V):
            grad_m = grad.to(dtype=momentum.dtype)
            grad_v = grad.to(dtype=variance.dtype)

            momentum.lerp_(grad_m, 1.0 - beta1)
            variance.lerp_(grad_v.square(), 1.0 - beta2)

            denom = (
                variance.sqrt()
                .div_(bias_correction2_sqrt)
                .add_(epsilon)
            )

            param.mul_(1.0 - lr * weight_decay)
            param.addcdiv_(
                momentum,
                denom,
                value=-lr / bias_correction1,
            )

        yield

    class Muon(BaseMuon):
        def _create_adamw_tasks(
            self,
            param_groups,
            algo_name="adamw",
        ):
            for group in param_groups:
                assert group["algorithm"] == algo_name

                params = [
                    p for p in group["params"]
                    if p.grad is not None
                ]
                if not params:
                    continue

                gradients = [p.grad for p in params]
                states = [
                    self._get_or_initialize_state(p, algo_name)
                    for p in params
                ]

                momentums = [s["momentum"] for s in states]
                variances = [s["variance"] for s in states]

                yield muon_module.AsyncTask(
                    _adamw_compat_async(
                        X=muon_module.to_local(params),
                        G=muon_module.to_local(gradients),
                        M=muon_module.to_local(momentums),
                        V=muon_module.to_local(variances),
                        lr=float(group["lr"]),
                        beta1=float(group["beta1"]),
                        beta2=float(group["beta2"]),
                        weight_decay=float(group["weight_decay"]),
                        step=int(group["step"]),
                        epsilon=float(group["epsilon"]),
                    )
                )

    optimizer = Muon(
        grouping.param_groups,
        distributed_mesh=distributed_mesh,
        lr=lr,
        mu=momentum,
        betas=betas,
        weight_decay=weight_decay,
        epsilon=eps,
        nesterov=nesterov,
        adjust_lr=adjust_lr,
        flatten=False,
        use_triton=False,
        dampening=0.0,
        newton_schulz_func_name=backend,
        muon_ns_steps=5,
        pre_orth_update_name="default",
        headwise=False,
        adamw_lr_scale=adamw_lr_scale,
    )
    optimizer.dion_muon_grouping = grouping
    optimizer.dion_muon_effective_config = {
        "lr": lr,
        "momentum": momentum,
        "betas": betas,
        "eps": eps,
        "weight_decay": weight_decay,
        "nesterov": nesterov,
        "adjust_lr": adjust_lr,
        "adamw_lr_scale": adamw_lr_scale,
        "effective_adamw_lr": lr * adamw_lr_scale,
        "backend": backend,
        "use_triton": False,
    }
    print(
        "Dion Muon grouping: "
        f"trainable={grouping.trainable_tensor_count} tensors/{grouping.trainable_numel} numel, "
        f"muon={grouping.muon_tensor_count}/{grouping.muon_numel}, "
        f"adamw_fallback={grouping.adamw_tensor_count}/{grouping.adamw_numel}"
    )
    return optimizer
