"""Generic autodiff-based online COLA wrappers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping, Sequence, TypeAlias

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import clip_grad_norm_

from .update_rule import COLAState, COLAUpdateRule

TensorRef: TypeAlias = str | Callable[["COLAStepOutput"], torch.Tensor | None]
StepAdapter: TypeAlias = Callable[[nn.Module, Any, Any], "COLAStepOutput"]
ObjectiveFn: TypeAlias = Callable[["COLAStepOutput", Any], torch.Tensor]
ProxyFn: TypeAlias = Callable[[torch.Tensor, torch.Tensor, "COLAStepOutput"], torch.Tensor]
SlopeFn: TypeAlias = Callable[[torch.Tensor, torch.Tensor, "COLAStepOutput"], torch.Tensor]
LoopUpdateMode: TypeAlias = Literal["standard", "residual"]
AdapterPredicate: TypeAlias = Callable[[nn.Module], bool]


_STEP_ADAPTER_REGISTRY: list[tuple[int, AdapterPredicate, StepAdapter]] = []


def register_step_adapter(
    predicate: AdapterPredicate,
    adapter: StepAdapter,
    *,
    priority: int = 0,
) -> None:
    """Register a reusable step adapter for modules with custom recurrence semantics."""

    _STEP_ADAPTER_REGISTRY.append((int(priority), predicate, adapter))
    _STEP_ADAPTER_REGISTRY.sort(key=lambda item: item[0], reverse=True)


def detach_tree(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach()
    if isinstance(value, tuple):
        return tuple(detach_tree(item) for item in value)
    if isinstance(value, list):
        return [detach_tree(item) for item in value]
    if isinstance(value, dict):
        return {key: detach_tree(item) for key, item in value.items()}
    return value


def _tree_signature(value: Any) -> Any:
    if torch.is_tensor(value):
        return ("tensor", tuple(value.shape))
    if isinstance(value, tuple):
        return ("tuple", tuple(_tree_signature(item) for item in value))
    if isinstance(value, list):
        return ("list", tuple(_tree_signature(item) for item in value))
    if isinstance(value, dict):
        return ("dict", tuple((key, _tree_signature(item)) for key, item in sorted(value.items())))
    return type(value).__name__


def _first_tensor(value: Any) -> torch.Tensor | None:
    if torch.is_tensor(value):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            found = _first_tensor(item)
            if found is not None:
                return found
        return None
    if isinstance(value, dict):
        for item in value.values():
            found = _first_tensor(item)
            if found is not None:
                return found
        return None
    return None


def _normalize_dims(dims: int | Sequence[int] | None, ndim: int) -> tuple[int, ...]:
    if dims is None:
        return ()
    if isinstance(dims, int):
        dims = (dims,)
    normalized = []
    for dim in dims:
        dim = int(dim)
        if dim < 0:
            dim += ndim
        if dim < 0 or dim >= ndim:
            raise ValueError(f"reduction dim {dim} is invalid for tensor ndim={ndim}")
        normalized.append(dim)
    return tuple(sorted(set(normalized)))


def infer_reduction_layout(
    tensor: torch.Tensor,
    reduction_dims: int | Sequence[int] | None,
    keepdim: bool | None,
) -> tuple[tuple[int, ...], bool]:
    if reduction_dims is not None:
        return _normalize_dims(reduction_dims, tensor.ndim), bool(False if keepdim is None else keepdim)
    if tensor.ndim <= 1:
        return (), False
    if tensor.ndim == 2:
        return (0,), False if keepdim is None else bool(keepdim)
    if tensor.ndim == 3:
        return (0, 1), False if keepdim is None else bool(keepdim)
    dims = (0,) + tuple(range(2, tensor.ndim))
    return dims, True if keepdim is None else bool(keepdim)


def reduce_shape(shape: Sequence[int], dims: Sequence[int], keepdim: bool) -> tuple[int, ...]:
    dims = tuple(int(dim) for dim in dims)
    if not dims:
        return tuple(int(size) for size in shape)
    if keepdim:
        reduced = list(int(size) for size in shape)
        for dim in dims:
            reduced[dim] = 1
        return tuple(reduced)
    return tuple(int(size) for index, size in enumerate(shape) if index not in dims)


def _get_member(value: Any, key: str) -> Any:
    if isinstance(value, COLAStepOutput) and key in value.tensors:
        return value.tensors[key]
    if isinstance(value, Mapping):
        return value[key]
    return getattr(value, key)


def _parse_path(path: str) -> list[str | int]:
    tokens: list[str | int] = []
    current = []
    index = 0
    while index < len(path):
        char = path[index]
        if char == ".":
            if current:
                tokens.append("".join(current))
                current.clear()
            index += 1
            continue
        if char == "[":
            if current:
                tokens.append("".join(current))
                current.clear()
            end = path.index("]", index)
            item = path[index + 1 : end].strip()
            if item.isdigit():
                tokens.append(int(item))
            else:
                tokens.append(item.strip("\"'"))
            index = end + 1
            continue
        current.append(char)
        index += 1
    if current:
        tokens.append("".join(current))
    return tokens


def resolve_reference(reference: TensorRef | None, step_output: "COLAStepOutput") -> torch.Tensor | None:
    if reference is None:
        return None
    if callable(reference):
        return reference(step_output)
    if reference in step_output.tensors:
        return step_output.tensors[reference]
    value: Any = step_output
    for token in _parse_path(reference):
        value = _get_member(value, token) if isinstance(token, str) else value[token]
    if value is None:
        return None
    if not torch.is_tensor(value):
        raise TypeError(f"Reference {reference!r} did not resolve to a tensor, got {type(value).__name__}")
    return value


def maybe_resolve_reference(reference: TensorRef | None, step_output: "COLAStepOutput") -> torch.Tensor | None:
    if reference is None:
        return None
    try:
        return resolve_reference(reference, step_output)
    except (AttributeError, KeyError, IndexError, TypeError):
        return None


def _broadcast_reset_mask(reset_mask: torch.Tensor, reference: torch.Tensor, batch_dim: int) -> torch.Tensor:
    if reset_mask.ndim != 1:
        raise ValueError(f"reset_mask must be 1D, got shape={tuple(reset_mask.shape)}")
    batch_dim = int(batch_dim)
    if batch_dim < 0:
        batch_dim += reference.ndim
    if batch_dim < 0 or batch_dim >= reference.ndim:
        raise ValueError(f"batch_dim={batch_dim} is invalid for tensor with ndim={reference.ndim}")
    if reference.shape[batch_dim] != reset_mask.shape[0]:
        raise ValueError(
            f"reset_mask length {reset_mask.shape[0]} does not match tensor batch dim {reference.shape[batch_dim]}"
        )
    view_shape = [1] * reference.ndim
    view_shape[batch_dim] = reset_mask.shape[0]
    return reset_mask.view(*view_shape)


def build_transition_weights(
    reset_mask: torch.Tensor | None,
    reference: torch.Tensor,
    *,
    batch_dim: int,
) -> torch.Tensor | None:
    if reset_mask is None:
        return None
    broadcast_mask = _broadcast_reset_mask(reset_mask.to(dtype=torch.bool), reference, batch_dim)
    return (~broadcast_mask).to(dtype=reference.dtype)


def _mask_prev_tensor_(tensor: torch.Tensor | None, reset_mask: torch.Tensor | None, *, batch_dim: int) -> None:
    if tensor is None or reset_mask is None:
        return
    tensor.masked_fill_(_broadcast_reset_mask(reset_mask.to(dtype=torch.bool), tensor, batch_dim), 0.0)


def _accumulate_grads(parameters: Sequence[nn.Parameter], grads: Sequence[torch.Tensor | None]) -> None:
    for param, grad in zip(parameters, grads):
        if grad is None:
            continue
        if param.grad is None:
            param.grad = grad.detach().clone()
        else:
            param.grad.add_(grad.detach())


def _clear_grads(parameters: Sequence[nn.Parameter]) -> None:
    for param in parameters:
        param.grad = None


def _resolve_batch_scale(reference: torch.Tensor, batch_dim: int) -> float:
    if reference.ndim <= 0:
        return 1.0
    dim = int(batch_dim)
    if dim < 0:
        dim += reference.ndim
    if dim < 0 or dim >= reference.ndim:
        return 1.0
    return float(max(int(reference.shape[dim]), 1))


@dataclass
class COLAStepOutput:
    """Standardized single-step output consumed by the generic COLA wrapper."""

    output: Any
    next_state: Any
    tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    local_loss: torch.Tensor | None = None
    reset_mask: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._register_tensor_aliases()

    def _register_tensor_aliases(self) -> None:
        if torch.is_tensor(self.output):
            self.tensors.setdefault("output", self.output)
        if torch.is_tensor(self.next_state):
            self.tensors.setdefault("state", self.next_state)
            self.tensors.setdefault("activation", self.next_state)
        self._register_nested("output", self.output)
        self._register_nested("next_state", self.next_state)

    def _register_nested(self, prefix: str, value: Any) -> None:
        if torch.is_tensor(value):
            self.tensors.setdefault(prefix, value)
            if prefix == "next_state":
                self.tensors.setdefault("state", value)
                self.tensors.setdefault("activation", value)
            return
        if isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                nested_prefix = f"{prefix}_{index}"
                self._register_nested(nested_prefix, item)
                if prefix == "next_state" and torch.is_tensor(item):
                    self.tensors.setdefault(f"state_{index}", item)
                if prefix == "output" and torch.is_tensor(item):
                    self.tensors.setdefault(f"output_{index}", item)
            return
        if isinstance(value, dict):
            for key, item in value.items():
                self._register_nested(f"{prefix}_{key}", item)

    def detached(self) -> "COLAStepOutput":
        return COLAStepOutput(
            output=detach_tree(self.output),
            next_state=detach_tree(self.next_state),
            tensors={key: value.detach() for key, value in self.tensors.items()},
            local_loss=None if self.local_loss is None else self.local_loss.detach(),
            reset_mask=None if self.reset_mask is None else self.reset_mask.detach(),
            metadata=dict(self.metadata),
        )


def normalize_step_output(raw: Any, previous_state: Any = None) -> COLAStepOutput:
    if isinstance(raw, COLAStepOutput):
        return raw
    if isinstance(raw, Mapping):
        output = raw.get("output")
        next_state = raw.get("next_state")
        if next_state is None and "state" in raw:
            next_state = raw["state"]
        if output is None:
            output = raw.get("activation", next_state)
        if next_state is None:
            next_state = output
        tensor_keys = {"output", "next_state", "state", "activation", "local_loss", "reset_mask", "metadata"}
        tensors = {key: value for key, value in raw.items() if key not in tensor_keys and torch.is_tensor(value)}
        if torch.is_tensor(raw.get("state")):
            tensors.setdefault("state", raw["state"])
        if torch.is_tensor(raw.get("activation")):
            tensors.setdefault("activation", raw["activation"])
        return COLAStepOutput(
            output=output,
            next_state=next_state,
            tensors=tensors,
            local_loss=raw.get("local_loss"),
            reset_mask=raw.get("reset_mask"),
            metadata=dict(raw.get("metadata", {})),
        )
    if torch.is_tensor(raw):
        return COLAStepOutput(output=raw, next_state=raw)
    if isinstance(raw, (tuple, list)):
        if previous_state is not None and _tree_signature(raw) == _tree_signature(previous_state):
            output = _first_tensor(raw)
            return COLAStepOutput(output=output if output is not None else raw, next_state=raw)
        if len(raw) == 2:
            return COLAStepOutput(output=raw[0], next_state=raw[1])
        output = _first_tensor(raw)
        return COLAStepOutput(output=output if output is not None else raw, next_state=raw)
    raise TypeError(
        "COLA step functions must return a tensor, tuple/list, mapping, or COLAStepOutput; "
        f"got {type(raw).__name__}"
    )


def default_step_adapter(module: nn.Module, input_t: Any, state: Any = None, **kwargs: Any) -> COLAStepOutput:
    if hasattr(module, "cola_step"):
        raw = module.cola_step(input_t, state, **kwargs)  # type: ignore[misc]
    elif hasattr(module, "forward_step"):
        raw = module.forward_step(input_t, state, **kwargs)  # type: ignore[misc]
    elif state is None:
        raw = module(input_t, **kwargs)
    else:
        raw = module(input_t, state, **kwargs)
    return normalize_step_output(raw, previous_state=state)


def rnn_cell_step_adapter(module: nn.Module, input_t: torch.Tensor, state: torch.Tensor | None = None) -> COLAStepOutput:
    if not isinstance(module, nn.RNNCell):
        raise TypeError(f"rnn_cell_step_adapter expects nn.RNNCell, got {type(module).__name__}")
    if state is None:
        state = input_t.new_zeros(*input_t.shape[:-1], module.hidden_size)
    preactivation = F.linear(input_t, module.weight_ih, module.bias_ih) + F.linear(state, module.weight_hh, module.bias_hh)
    if module.nonlinearity == "relu":
        hidden = torch.relu(preactivation)
    else:
        hidden = torch.tanh(preactivation)
    return COLAStepOutput(
        output=hidden,
        next_state=hidden,
        tensors={
            "state": preactivation,
            "activation": hidden,
            "hidden": hidden,
            "preactivation": preactivation,
            "previous_hidden": state,
        },
    )


def gru_cell_step_adapter(module: nn.Module, input_t: torch.Tensor, state: torch.Tensor | None = None) -> COLAStepOutput:
    if not isinstance(module, nn.GRUCell):
        raise TypeError(f"gru_cell_step_adapter expects nn.GRUCell, got {type(module).__name__}")
    if state is None:
        state = input_t.new_zeros(*input_t.shape[:-1], module.hidden_size)
    gate_input = F.linear(input_t, module.weight_ih, module.bias_ih)
    gate_hidden = F.linear(state, module.weight_hh, module.bias_hh)
    i_r, i_z, i_n = gate_input.chunk(3, dim=-1)
    h_r, h_z, h_n = gate_hidden.chunk(3, dim=-1)
    reset_gate = torch.sigmoid(i_r + h_r)
    update_gate = torch.sigmoid(i_z + h_z)
    candidate_preact = i_n + reset_gate * h_n
    candidate = torch.tanh(candidate_preact)
    hidden = (1.0 - update_gate) * candidate + update_gate * state
    return COLAStepOutput(
        output=hidden,
        next_state=hidden,
        tensors={
            "state": candidate_preact,
            "activation": hidden,
            "hidden": hidden,
            "candidate": candidate,
            "candidate_preact": candidate_preact,
            "reset_gate": reset_gate,
            "update_gate": update_gate,
            "previous_hidden": state,
        },
    )


def lstm_cell_step_adapter(
    module: nn.Module,
    input_t: torch.Tensor,
    state: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> COLAStepOutput:
    if not isinstance(module, nn.LSTMCell):
        raise TypeError(f"lstm_cell_step_adapter expects nn.LSTMCell, got {type(module).__name__}")
    if state is None:
        hidden_prev = input_t.new_zeros(*input_t.shape[:-1], module.hidden_size)
        cell_prev = input_t.new_zeros(*input_t.shape[:-1], module.hidden_size)
    else:
        hidden_prev, cell_prev = state
    gates = F.linear(input_t, module.weight_ih, module.bias_ih) + F.linear(
        hidden_prev,
        module.weight_hh,
        module.bias_hh,
    )
    input_preact, forget_preact, candidate_preact, output_preact = gates.chunk(4, dim=-1)
    input_gate = torch.sigmoid(input_preact)
    forget_gate = torch.sigmoid(forget_preact)
    candidate = torch.tanh(candidate_preact)
    output_gate = torch.sigmoid(output_preact)
    cell = forget_gate * cell_prev + input_gate * candidate
    tanh_cell = torch.tanh(cell)
    hidden = output_gate * tanh_cell
    return COLAStepOutput(
        output=hidden,
        next_state=(hidden, cell),
        tensors={
            "state": cell,
            "activation": hidden,
            "hidden": hidden,
            "hidden_state": hidden,
            "cell_state": cell,
            "cell": cell,
            "tanh_cell": tanh_cell,
            "gates": gates,
            "input_gate": input_gate,
            "forget_gate": forget_gate,
            "candidate": candidate,
            "output_gate": output_gate,
            "input_preact": input_preact,
            "forget_preact": forget_preact,
            "candidate_preact": candidate_preact,
            "output_preact": output_preact,
            "previous_hidden": hidden_prev,
            "previous_cell": cell_prev,
        },
    )


def infer_step_adapter(module: nn.Module, explicit: StepAdapter | None = None) -> StepAdapter:
    if explicit is not None:
        return explicit
    for _priority, predicate, adapter in _STEP_ADAPTER_REGISTRY:
        try:
            if predicate(module):
                return adapter
        except Exception:
            continue
    return default_step_adapter


register_step_adapter(lambda module: isinstance(module, nn.LSTMCell), lstm_cell_step_adapter, priority=30)
register_step_adapter(lambda module: isinstance(module, nn.GRUCell), gru_cell_step_adapter, priority=20)
register_step_adapter(lambda module: isinstance(module, nn.RNNCell), rnn_cell_step_adapter, priority=10)


@dataclass
class COLATargetSpec:
    """
    Describes one hidden tensor tracked by COLA.

    `state` should ideally resolve to the pre-activation / membrane-like tensor `x_t`,
    while `activation` resolves to `h_t`. If `activation` is omitted, COLA falls back
    to an identity slope.
    """

    name: str
    state: TensorRef = "state"
    activation: TensorRef | None = "activation"
    proxy: TensorRef | None = None
    feedback: TensorRef | None = None
    weights: TensorRef | None = None
    reset_mask: TensorRef | None = None
    extra_loop_term: TensorRef | None = None
    slope_fn: SlopeFn | None = None
    proxy_fn: ProxyFn | None = None
    reduction_dims: int | Sequence[int] | None = None
    keepdim: bool | None = None
    batch_dim: int = 0
    alpha_rho: float = 0.995
    alpha_clip_min: float = -0.99
    alpha_clip_max: float = 0.99
    mu_rho: float = 0.98
    mu_cap: float = 0.99
    denom_floor: float = 1e-3
    epsilon: float = 1e-8
    alpha_energy_shrink: float = 0.0
    mu_energy_shrink: float = 0.0
    shared_prior_dims: int | Sequence[int] | None = None
    shared_prior_factor: float = 0.0
    loop_update: LoopUpdateMode = "standard"
    stats_dtype: torch.dtype = torch.float32

    def resolved_layout(self, reference: torch.Tensor) -> tuple[tuple[int, ...], bool]:
        return infer_reduction_layout(reference, self.reduction_dims, self.keepdim)

    def build_rule(self, reference: torch.Tensor) -> COLAUpdateRule:
        reduction_dims, keepdim = self.resolved_layout(reference)
        return COLAUpdateRule(
            reduction_dims=reduction_dims,
            keepdim=keepdim,
            alpha_rho=self.alpha_rho,
            alpha_clip_min=self.alpha_clip_min,
            alpha_clip_max=self.alpha_clip_max,
            loop_rho=self.mu_rho,
            loop_cap=self.mu_cap,
            denom_floor=self.denom_floor,
            epsilon=self.epsilon,
            alpha_energy_shrink=self.alpha_energy_shrink,
            loop_energy_shrink=self.mu_energy_shrink,
            shared_prior_dims=self.shared_prior_dims,
            shared_prior_factor=self.shared_prior_factor,
        )


@dataclass
class COLATargetRuntimeState:
    cola_state: COLAState
    prev_delta: torch.Tensor | None = None
    prev_feedback: torch.Tensor | None = None
    prev_slope: torch.Tensor | None = None

    def zero_(self) -> None:
        for tensor in (
            self.cola_state.alpha_num,
            self.cola_state.alpha_den,
            self.cola_state.alpha_hat,
            self.cola_state.loop_a2,
            self.cola_state.loop_ab,
            self.cola_state.loop_gain,
        ):
            tensor.zero_()
        self.prev_delta = None
        self.prev_feedback = None
        self.prev_slope = None

    def reset_where(
        self,
        rule: COLAUpdateRule,
        reset_mask: torch.Tensor | None,
        *,
        batch_dim: int,
        reset_state_stats: bool,
    ) -> None:
        if reset_mask is None:
            return
        if reset_state_stats:
            rule.reset_where(self.cola_state, reset_mask, batch_dim=batch_dim)
        _mask_prev_tensor_(self.prev_delta, reset_mask, batch_dim=batch_dim)
        _mask_prev_tensor_(self.prev_feedback, reset_mask, batch_dim=batch_dim)
        _mask_prev_tensor_(self.prev_slope, reset_mask, batch_dim=batch_dim)


@dataclass
class COLAWrapperState:
    recurrent_state: Any = None
    targets: dict[str, COLATargetRuntimeState] = field(default_factory=dict)
    step: int = 0

    def zero_(self) -> None:
        self.recurrent_state = None
        self.step = 0
        for target in self.targets.values():
            target.zero_()


@dataclass
class COLATargetStepResult:
    name: str
    local_error: torch.Tensor
    local_slope: torch.Tensor
    delta: torch.Tensor
    alpha: torch.Tensor
    loop_gain: torch.Tensor
    loop_gain_used: torch.Tensor
    proxy_loss: torch.Tensor


@dataclass
class COLAOnlineStepResult:
    output: Any
    next_state: Any
    local_loss: torch.Tensor
    proxy_loss: torch.Tensor
    replay_loss: torch.Tensor | None
    target_results: dict[str, COLATargetStepResult]
    step: int


class COLALayerWrapper(nn.Module):
    """
    Generic online COLA wrapper around recurrent or recurrent-equivalent modules.

    The wrapper uses `torch.autograd.grad` at every step to extract:
    - the instantaneous local error `dL_t / dx_t`
    - the local slope `dh_t / dx_t`

    and then applies the COLA closed-form solve with online EMA statistics for
    `alpha` and `mu` (stored as `loop_gain` in the shared update-rule module).
    """

    def __init__(
        self,
        module: nn.Module,
        *,
        target_specs: Sequence[COLATargetSpec] | None = None,
        step_adapter: StepAdapter | None = None,
        local_objective: ObjectiveFn | None = None,
        replay_objective: ObjectiveFn | None = None,
        local_head: nn.Module | None = None,
        loss_fn: Callable[[Any, Any], torch.Tensor] | None = None,
        core_params: Sequence[nn.Parameter] | None = None,
        replay_params: Sequence[nn.Parameter] | None = None,
        detach_recurrent_state: bool = True,
        recurrent_mode: Literal["temporal", "iterative", "depth"] = "temporal",
    ) -> None:
        super().__init__()
        self.module = module
        self.local_head = local_head
        self.loss_fn = loss_fn
        self.local_objective = local_objective
        self.replay_objective = replay_objective
        self.detach_recurrent_state = bool(detach_recurrent_state)
        self.recurrent_mode = recurrent_mode
        self.step_adapter = infer_step_adapter(module, explicit=step_adapter)
        self.target_specs = list(target_specs) if target_specs is not None else [COLATargetSpec(name="hidden")]
        self._spec_by_name = {spec.name: spec for spec in self.target_specs}
        self._rules = nn.ModuleDict()
        self._resolved_layouts: dict[str, tuple[tuple[int, ...], bool]] = {}
        self._preserve_batch_stats: dict[str, bool] = {}
        self._core_params = tuple(core_params) if core_params is not None else None
        self._replay_params = tuple(replay_params) if replay_params is not None else None
        self.runtime_state = COLAWrapperState()

    def build_runtime_state(self, initial_state: Any = None) -> COLAWrapperState:
        return COLAWrapperState(recurrent_state=detach_tree(initial_state), targets={}, step=0)

    def reset_runtime_state(self, runtime_state: COLAWrapperState | None = None) -> None:
        target_state = self.runtime_state if runtime_state is None else runtime_state
        target_state.zero_()

    def _resolve_runtime_state(self, runtime_state: COLAWrapperState | None, initial_state: Any) -> COLAWrapperState:
        state = self.runtime_state if runtime_state is None else runtime_state
        if state.recurrent_state is None and initial_state is not None:
            state.recurrent_state = detach_tree(initial_state)
        return state

    def _resolve_local_objective(self) -> ObjectiveFn:
        if self.local_objective is not None:
            return self.local_objective
        if self.local_head is None or self.loss_fn is None:
            raise ValueError(
                "COLALayerWrapper requires either `local_objective`, a pre-filled `step_output.local_loss`, "
                "or `local_head + loss_fn`."
            )
        return lambda step_output, target: self.loss_fn(self.local_head(step_output.output), target)

    def _resolve_replay_objective(self) -> ObjectiveFn | None:
        if self.replay_objective is not None:
            return self.replay_objective
        if self.local_head is None or self.loss_fn is None:
            return None
        return lambda step_output, target: self.loss_fn(self.local_head(step_output.output), target)

    def _resolve_core_params(self, override: Sequence[nn.Parameter] | None) -> list[nn.Parameter]:
        if override is not None:
            return list(override)
        if self._core_params is not None:
            return list(self._core_params)
        return list(self.module.parameters())

    def _resolve_replay_params(self, override: Sequence[nn.Parameter] | None) -> list[nn.Parameter]:
        if override is not None:
            return list(override)
        if self._replay_params is not None:
            return list(self._replay_params)
        if self.local_head is None:
            return []
        return list(self.local_head.parameters())

    def _ensure_target_state(
        self,
        spec: COLATargetSpec,
        step_output: COLAStepOutput,
        runtime_state: COLAWrapperState,
    ) -> tuple[COLAUpdateRule, COLATargetRuntimeState]:
        state_tensor = resolve_reference(spec.state, step_output)
        if state_tensor is None:
            raise ValueError(f"COLA target {spec.name!r} could not resolve its `state` tensor")
        if spec.name not in self._rules:
            rule = spec.build_rule(state_tensor)
            self._rules[spec.name] = rule
            dims, keepdim = spec.resolved_layout(state_tensor)
            self._resolved_layouts[spec.name] = (dims, keepdim)
            self._preserve_batch_stats[spec.name] = int(spec.batch_dim) not in dims
        rule = self._rules[spec.name]
        if spec.name not in runtime_state.targets:
            dims, keepdim = self._resolved_layouts[spec.name]
            state_shape = reduce_shape(state_tensor.shape, dims, keepdim)
            runtime_state.targets[spec.name] = COLATargetRuntimeState(
                cola_state=rule.build_state(state_shape, device=state_tensor.device, dtype=spec.stats_dtype)
            )
        return rule, runtime_state.targets[spec.name]

    def _compute_local_slope(
        self,
        spec: COLATargetSpec,
        step_output: COLAStepOutput,
        state_tensor: torch.Tensor,
        activation_tensor: torch.Tensor,
    ) -> torch.Tensor:
        if spec.slope_fn is not None:
            return spec.slope_fn(state_tensor, activation_tensor, step_output)
        if activation_tensor is state_tensor:
            return torch.ones_like(state_tensor)
        slope = torch.autograd.grad(
            activation_tensor,
            state_tensor,
            grad_outputs=torch.ones_like(activation_tensor),
            retain_graph=True,
            allow_unused=True,
        )[0]
        if slope is None:
            return torch.zeros_like(state_tensor)
        return slope

    def _build_target_result(
        self,
        spec: COLATargetSpec,
        step_output: COLAStepOutput,
        local_loss: torch.Tensor,
        runtime_state: COLAWrapperState,
    ) -> tuple[COLATargetStepResult, torch.Tensor]:
        rule, target_state = self._ensure_target_state(spec, step_output, runtime_state)
        state_tensor = resolve_reference(spec.state, step_output)
        if state_tensor is None:
            raise ValueError(f"COLA target {spec.name!r} could not resolve its `state` tensor")
        activation_tensor = maybe_resolve_reference(spec.activation, step_output)
        if activation_tensor is None:
            activation_tensor = state_tensor
        proxy_tensor = maybe_resolve_reference(spec.proxy, step_output)
        if proxy_tensor is None:
            proxy_tensor = state_tensor
        reset_mask = maybe_resolve_reference(spec.reset_mask, step_output)
        if reset_mask is None:
            reset_mask = step_output.reset_mask
        if reset_mask is not None:
            reset_mask = reset_mask.to(dtype=torch.bool)
        target_state.reset_where(
            rule,
            reset_mask,
            batch_dim=spec.batch_dim,
            reset_state_stats=self._preserve_batch_stats[spec.name],
        )

        local_error = torch.autograd.grad(
            local_loss,
            state_tensor,
            retain_graph=True,
            allow_unused=True,
        )[0]
        if local_error is None:
            local_error = torch.zeros_like(state_tensor)
        local_slope = self._compute_local_slope(spec, step_output, state_tensor, activation_tensor)

        batch_scale = _resolve_batch_scale(state_tensor, spec.batch_dim)
        error_stats = (local_error * batch_scale).to(dtype=spec.stats_dtype)
        slope_stats = local_slope.to(dtype=spec.stats_dtype)
        feedback = maybe_resolve_reference(spec.feedback, step_output)
        if feedback is None:
            if activation_tensor is state_tensor:
                feedback = local_error
            else:
                feedback = torch.autograd.grad(
                    local_loss,
                    activation_tensor,
                    retain_graph=True,
                    allow_unused=True,
                )[0]
                if feedback is None:
                    feedback = local_error
        feedback_stats = (feedback * batch_scale).to(dtype=spec.stats_dtype)

        extra_loop_term = maybe_resolve_reference(spec.extra_loop_term, step_output)
        extra_loop_term_stats = None if extra_loop_term is None else extra_loop_term.to(dtype=spec.stats_dtype)

        weight_tensor = maybe_resolve_reference(spec.weights, step_output)
        if weight_tensor is not None:
            weight_tensor = weight_tensor.to(device=error_stats.device, dtype=error_stats.dtype)
        transition_weights = build_transition_weights(reset_mask, error_stats, batch_dim=spec.batch_dim)
        if transition_weights is not None:
            weight_tensor = transition_weights if weight_tensor is None else weight_tensor * transition_weights

        loop_gain_used = rule.project_loop_gain(
            target_state.cola_state.loop_gain,
            slope_stats,
            extra_loop_term=extra_loop_term_stats,
        )
        delta_stats = rule.closed_form_delta(
            local_source=error_stats,
            local_slope=slope_stats,
            loop_gain=loop_gain_used,
            extra_loop_term=extra_loop_term_stats,
        )
        delta_param = rule.closed_form_delta(
            local_source=local_error.to(dtype=spec.stats_dtype),
            local_slope=slope_stats,
            loop_gain=loop_gain_used,
            extra_loop_term=extra_loop_term_stats,
        )
        rule.update_alpha(target_state.cola_state, delta_stats.detach(), target_state.prev_delta, weights=weight_tensor)
        if spec.loop_update == "residual":
            rule.update_loop_gain_residual(
                state=target_state.cola_state,
                feedback=feedback_stats,
                local_slope=slope_stats,
                prev_feedback=target_state.prev_feedback,
                prev_local_slope=target_state.prev_slope,
                weights=weight_tensor,
            )
        else:
            rule.update_loop_gain_standard(
                state=target_state.cola_state,
                feedback=feedback_stats,
                local_slope=slope_stats,
                prev_feedback=target_state.prev_feedback,
                prev_local_slope=target_state.prev_slope,
                weights=weight_tensor,
            )

        target_state.prev_delta = delta_stats.detach()
        target_state.prev_feedback = feedback_stats.detach()
        target_state.prev_slope = slope_stats.detach()

        if spec.proxy_fn is not None:
            proxy_loss = spec.proxy_fn(delta_param.detach(), proxy_tensor, step_output)
        else:
            proxy_loss = (delta_param.detach().to(dtype=proxy_tensor.dtype) * proxy_tensor).sum()

        return (
            COLATargetStepResult(
                name=spec.name,
                local_error=local_error.detach(),
                local_slope=local_slope.detach(),
                delta=delta_stats.detach(),
                alpha=target_state.cola_state.alpha_hat.detach().clone(),
                loop_gain=target_state.cola_state.loop_gain.detach().clone(),
                loop_gain_used=loop_gain_used.detach().clone(),
                proxy_loss=proxy_loss.detach(),
            ),
            proxy_loss,
        )

    def online_step(
        self,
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
        optimizer: torch.optim.Optimizer | None = None,
        assign_grads: bool = True,
        zero_grad: bool = True,
        clip_grad_norm: float | None = None,
    ) -> COLAOnlineStepResult:
        state = self._resolve_runtime_state(runtime_state, initial_state)
        recurrent_state = detach_tree(state.recurrent_state) if self.detach_recurrent_state else state.recurrent_state
        step_output = self.step_adapter(self.module, input_t, recurrent_state, **dict(step_kwargs or {}))

        local_loss: torch.Tensor
        if step_output.local_loss is not None:
            local_loss = step_output.local_loss
        else:
            objective = self._resolve_local_objective() if local_objective is None else local_objective
            local_loss = objective(step_output, target)
        replay_fn = self._resolve_replay_objective() if replay_objective is None else replay_objective
        replay_loss = None if replay_fn is None else replay_fn(step_output.detached(), target)

        target_results: dict[str, COLATargetStepResult] = {}
        proxy_loss: torch.Tensor | None = None
        for spec in self.target_specs:
            result, proxy_term = self._build_target_result(spec, step_output, local_loss, state)
            target_results[spec.name] = result
            proxy_loss = proxy_term if proxy_loss is None else proxy_loss + proxy_term
        if proxy_loss is None:
            proxy_loss = local_loss.detach().new_zeros(())

        core_parameters = self._resolve_core_params(core_params)
        replay_parameters = self._resolve_replay_params(replay_params)
        if assign_grads:
            if zero_grad:
                _clear_grads(core_parameters)
                _clear_grads(replay_parameters)
            core_grads = (
                torch.autograd.grad(proxy_loss, core_parameters, retain_graph=replay_loss is not None, allow_unused=True)
                if len(core_parameters)
                else []
            )
            _accumulate_grads(core_parameters, core_grads)
            if replay_loss is not None and len(replay_parameters):
                replay_grads = torch.autograd.grad(replay_loss, replay_parameters, allow_unused=True)
                _accumulate_grads(replay_parameters, replay_grads)
            if clip_grad_norm is not None and clip_grad_norm > 0.0:
                clip_grad_norm_(core_parameters + replay_parameters, float(clip_grad_norm))
            if optimizer is not None:
                optimizer.step()

        detached_next_state = detach_tree(step_output.next_state) if self.detach_recurrent_state else step_output.next_state
        state.recurrent_state = detached_next_state
        state.step += 1

        return COLAOnlineStepResult(
            output=detach_tree(step_output.output),
            next_state=detach_tree(detached_next_state),
            local_loss=local_loss.detach(),
            proxy_loss=proxy_loss.detach(),
            replay_loss=None if replay_loss is None else replay_loss.detach(),
            target_results=target_results,
            step=state.step,
        )
