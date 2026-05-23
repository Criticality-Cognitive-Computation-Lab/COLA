"""Optimizer-style integration for online COLA updates."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from .autodiff import COLALayerWrapper, COLAOnlineStepResult, COLAWrapperState, ObjectiveFn

COLAUpdateMode = Literal["sgd", "adam", "adamw"]


def _as_tuple(params: Iterable[nn.Parameter] | None) -> tuple[nn.Parameter, ...] | None:
    if params is None:
        return None
    return tuple(params)


def _normalize_update_mode(update_mode: str) -> COLAUpdateMode:
    mode = str(update_mode).strip().lower()
    if mode not in {"sgd", "adam", "adamw"}:
        raise ValueError("update_mode must be one of {'sgd', 'adam', 'adamw'}")
    return mode  # type: ignore[return-value]


class COLAOptimizer(Optimizer):
    """
    PyTorch optimizer facade for COLA online learning.

    The COLA-specific credit assignment is computed by `COLALayerWrapper`.
    This optimizer owns the standard optimizer responsibilities:
    `param_groups`, per-parameter `state`, gradient clearing, gradient clipping
    coordination, and SGD/Adam/AdamW-style parameter updates.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter] | Iterable[dict[str, Any]] | None = None,
        *,
        core_params: Iterable[nn.Parameter] | None = None,
        replay_params: Iterable[nn.Parameter] | None = None,
        lr: float = 1e-3,
        update_mode: COLAUpdateMode = "sgd",
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        amsgrad: bool = False,
        maximize: bool = False,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if nesterov and (momentum <= 0.0 or dampening != 0.0):
            raise ValueError("Nesterov momentum requires a positive momentum and zero dampening")

        core_tuple = _as_tuple(core_params)
        replay_tuple = _as_tuple(replay_params)
        self._validate_disjoint_roles(core_tuple, replay_tuple)

        optimizer_params: Any
        if params is None:
            optimizer_params = []
            if core_tuple:
                optimizer_params.append({"params": list(core_tuple), "cola_role": "core"})
            if replay_tuple:
                optimizer_params.append({"params": list(replay_tuple), "cola_role": "replay"})
        else:
            optimizer_params = params

        defaults = dict(
            lr=float(lr),
            update_mode=_normalize_update_mode(update_mode),
            momentum=float(momentum),
            dampening=float(dampening),
            weight_decay=float(weight_decay),
            nesterov=bool(nesterov),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            amsgrad=bool(amsgrad),
            maximize=bool(maximize),
        )
        super().__init__(optimizer_params, defaults)
        self._core_params = core_tuple
        self._replay_params = replay_tuple

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self._core_params = getattr(self, "_core_params", None)
        self._replay_params = getattr(self, "_replay_params", None)
        for group in self.param_groups:
            group.setdefault("update_mode", "sgd")
            group.setdefault("momentum", 0.0)
            group.setdefault("dampening", 0.0)
            group.setdefault("weight_decay", 0.0)
            group.setdefault("nesterov", False)
            group.setdefault("betas", (0.9, 0.999))
            group.setdefault("eps", 1e-8)
            group.setdefault("amsgrad", False)
            group.setdefault("maximize", False)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        super().add_param_group(param_group)
        self._validate_group(self.param_groups[-1])

    def core_parameters(self, wrapper: COLALayerWrapper | None = None) -> list[nn.Parameter]:
        if self._core_params is not None:
            return list(self._core_params)
        role_params = self._parameters_for_role("core")
        if role_params:
            return role_params
        if wrapper is not None:
            return wrapper._resolve_core_params(None)
        return [param for group in self.param_groups for param in group["params"]]

    def replay_parameters(self, wrapper: COLALayerWrapper | None = None) -> list[nn.Parameter]:
        if self._replay_params is not None:
            return list(self._replay_params)
        role_params = self._parameters_for_role("replay")
        if role_params:
            return role_params
        if wrapper is not None:
            return wrapper._resolve_replay_params(None)
        return []

    def online_step(
        self,
        wrapper: COLALayerWrapper,
        input_t: Any,
        runtime_state: COLAWrapperState | None = None,
        *,
        target: Any = None,
        initial_state: Any = None,
        step_kwargs: Mapping[str, Any] | None = None,
        local_objective: ObjectiveFn | None = None,
        replay_objective: ObjectiveFn | None = None,
        core_params: Sequence[nn.Parameter] | None = None,
        replay_params: Sequence[nn.Parameter] | None = None,
        assign_grads: bool = True,
        zero_grad: bool = True,
        clip_grad_norm: float | None = None,
    ) -> COLAOnlineStepResult:
        """
        Run one COLA online step and update parameters managed by this optimizer.

        `zero_grad=True` clears all optimizer-owned gradients before the wrapper
        materializes the COLA proxy gradients. Recurrent states and COLA running
        statistics are detached inside `COLALayerWrapper` before they are stored.
        """

        core_parameters = list(core_params) if core_params is not None else self.core_parameters(wrapper)
        replay_parameters = list(replay_params) if replay_params is not None else self.replay_parameters(wrapper)
        self._validate_managed(core_parameters + replay_parameters)

        if zero_grad:
            self.zero_grad(set_to_none=True)

        return wrapper.online_step(
            input_t,
            runtime_state=runtime_state,
            target=target,
            initial_state=initial_state,
            step_kwargs=step_kwargs,
            local_objective=local_objective,
            replay_objective=replay_objective,
            core_params=core_parameters,
            replay_params=replay_parameters,
            optimizer=self if assign_grads else None,
            assign_grads=assign_grads,
            zero_grad=False,
            clip_grad_norm=clip_grad_norm,
        )

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        """Perform one parameter update from already-materialized gradients."""

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            mode = _normalize_update_mode(group["update_mode"])
            if mode == "sgd":
                self._step_sgd_group(group)
            elif mode == "adam":
                self._step_adam_group(group, decoupled_weight_decay=False)
            else:
                self._step_adam_group(group, decoupled_weight_decay=True)
        return loss

    def _step_sgd_group(self, group: dict[str, Any]) -> None:
        lr = float(group["lr"])
        momentum = float(group["momentum"])
        dampening = float(group["dampening"])
        weight_decay = float(group["weight_decay"])
        nesterov = bool(group["nesterov"])
        maximize = bool(group["maximize"])

        for param in group["params"]:
            if param.grad is None:
                continue
            grad = self._usable_grad(param.grad, mode="SGD")
            if maximize:
                grad = -grad
            if weight_decay != 0.0:
                grad = grad.add(param, alpha=weight_decay)
            if momentum != 0.0:
                state = self.state[param]
                momentum_buffer = state.get("momentum_buffer")
                if momentum_buffer is None:
                    momentum_buffer = grad.detach().clone(memory_format=torch.preserve_format)
                else:
                    momentum_buffer.mul_(momentum).add_(grad, alpha=1.0 - dampening)
                state["momentum_buffer"] = momentum_buffer
                grad = grad.add(momentum_buffer, alpha=momentum) if nesterov else momentum_buffer
            param.add_(grad, alpha=-lr)

    def _step_adam_group(self, group: dict[str, Any], *, decoupled_weight_decay: bool) -> None:
        lr = float(group["lr"])
        beta1, beta2 = group["betas"]
        beta1 = float(beta1)
        beta2 = float(beta2)
        eps = float(group["eps"])
        weight_decay = float(group["weight_decay"])
        amsgrad = bool(group["amsgrad"])
        maximize = bool(group["maximize"])

        for param in group["params"]:
            if param.grad is None:
                continue
            if torch.is_complex(param):
                raise RuntimeError("COLAOptimizer Adam/AdamW paths do not support complex parameters")
            grad = self._usable_grad(param.grad, mode="AdamW" if decoupled_weight_decay else "Adam")
            if maximize:
                grad = -grad

            state = self.state[param]
            if len(state) == 0:
                state["step"] = torch.tensor(0.0)
                state["exp_avg"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                state["exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                if amsgrad:
                    state["max_exp_avg_sq"] = torch.zeros_like(param, memory_format=torch.preserve_format)

            state["step"].add_(1.0)
            if decoupled_weight_decay:
                if weight_decay != 0.0:
                    param.mul_(1.0 - lr * weight_decay)
            elif weight_decay != 0.0:
                grad = grad.add(param, alpha=weight_decay)

            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]
            exp_avg.lerp_(grad, 1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

            step = float(state["step"].item())
            bias_correction1 = 1.0 - beta1**step
            bias_correction2 = 1.0 - beta2**step
            step_size = lr / bias_correction1
            bias_correction2_sqrt = bias_correction2**0.5

            if amsgrad:
                max_exp_avg_sq = state["max_exp_avg_sq"]
                torch.maximum(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                denom = (max_exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps)
            else:
                denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(eps)
            param.addcdiv_(exp_avg, denom, value=-step_size)

    def _parameters_for_role(self, role: str) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for group in self.param_groups:
            if group.get("cola_role") == role:
                params.extend(group["params"])
        return params

    def _validate_managed(self, params: Sequence[nn.Parameter]) -> None:
        managed = {id(param) for group in self.param_groups for param in group["params"]}
        missing = [tuple(param.shape) for param in params if id(param) not in managed]
        if missing:
            raise ValueError(f"COLAOptimizer received parameters it does not manage: shapes={missing}")

    @staticmethod
    def _validate_disjoint_roles(
        core_params: Sequence[nn.Parameter] | None,
        replay_params: Sequence[nn.Parameter] | None,
    ) -> None:
        if core_params is None or replay_params is None:
            return
        core_ids = {id(param) for param in core_params}
        duplicates = [tuple(param.shape) for param in replay_params if id(param) in core_ids]
        if duplicates:
            raise ValueError(f"core_params and replay_params overlap: shapes={duplicates}")

    @staticmethod
    def _usable_grad(grad: Tensor, *, mode: str) -> Tensor:
        if grad.is_sparse:
            raise RuntimeError(f"COLAOptimizer {mode} path does not support sparse gradients")
        return grad

    @staticmethod
    def _validate_group(group: dict[str, Any]) -> None:
        group["update_mode"] = _normalize_update_mode(group["update_mode"])
        if group["lr"] < 0.0:
            raise ValueError(f"Invalid learning rate: {group['lr']}")
        if group["momentum"] < 0.0:
            raise ValueError(f"Invalid momentum value: {group['momentum']}")
        if group["weight_decay"] < 0.0:
            raise ValueError(f"Invalid weight_decay value: {group['weight_decay']}")
        if group["eps"] < 0.0:
            raise ValueError(f"Invalid epsilon value: {group['eps']}")
        beta1, beta2 = group["betas"]
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {beta1}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {beta2}")
        if group["nesterov"] and (group["momentum"] <= 0.0 or group["dampening"] != 0.0):
            raise ValueError("Nesterov momentum requires a positive momentum and zero dampening")
