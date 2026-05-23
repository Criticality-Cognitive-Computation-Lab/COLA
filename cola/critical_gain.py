"""Utilities for no-scan critical-gain initialization."""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F


def _copy_tensor_inplace(dst: torch.Tensor, src: torch.Tensor) -> None:
    with torch.no_grad():
        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))


def _clamp_gain(value: float, gain_min: float | None, gain_max: float | None) -> float:
    out = float(value)
    if gain_min is not None:
        out = max(float(gain_min), out)
    if gain_max is not None:
        out = min(float(gain_max), out)
    return out


def _clamp_log_gain(log_gain: float, gain_min: float | None, gain_max: float | None, eps: float) -> float:
    gain = math.exp(float(log_gain))
    gain = _clamp_gain(gain, gain_min, gain_max)
    return math.log(max(float(gain), float(eps)))


def _evaluate_lyapunov(model: Any, driver_input: torch.Tensor | Any, lyapunov_fn: Callable[[Any, Any], float]) -> float:
    reset_learning = getattr(model, "reset_learning_state", None)
    if callable(reset_learning):
        reset_learning()
    reset_buffers = getattr(model, "reset_state_buffers", None)
    if callable(reset_buffers):
        reset_buffers()
    return float(lyapunov_fn(model, driver_input))


def estimate_gain_from_lyapunov_scan(
    model: Any,
    gains: Sequence[float],
    driver_input: torch.Tensor | Any,
    *,
    lyapunov_fn: Callable[[Any, Any], float],
    critical_target: float = 0.0,
    seed: int | None = None,
) -> dict[str, float]:
    if not gains:
        raise ValueError("gains must contain at least one value.")

    previous_gain: float | None = None
    previous_lyap: float | None = None
    crossing_low: float | None = None
    crossing_high: float | None = None
    best_gain = float(gains[0])
    best_lambda = float("nan")
    best_distance = float("inf")

    for raw_gain in gains:
        gain = float(raw_gain)
        model.initialize_weights_with_gain(gain, seed=seed)
        lambda_pre = _evaluate_lyapunov(model, driver_input, lyapunov_fn)
        distance = abs(float(lambda_pre) - float(critical_target)) if math.isfinite(lambda_pre) else float("inf")
        if distance < best_distance:
            best_distance = distance
            best_gain = gain
            best_lambda = float(lambda_pre)
        if (
            previous_gain is not None
            and previous_lyap is not None
            and math.isfinite(previous_lyap)
            and math.isfinite(lambda_pre)
        ):
            prev_shift = float(previous_lyap) - float(critical_target)
            curr_shift = float(lambda_pre) - float(critical_target)
            if prev_shift == 0.0:
                crossing_low = float(previous_gain)
                crossing_high = float(previous_gain)
            elif curr_shift == 0.0:
                crossing_low = gain
                crossing_high = gain
            elif prev_shift * curr_shift < 0.0 and crossing_low is None:
                crossing_low = float(previous_gain)
                crossing_high = gain
        previous_gain = gain
        previous_lyap = float(lambda_pre)

    model.initialize_weights_with_gain(float(best_gain), seed=seed)
    return {
        "estimated_gain": float(best_gain),
        "lambda_pre": float(best_lambda),
        "critical_target": float(critical_target),
        "critical_low_gain": float(crossing_low) if crossing_low is not None else float("nan"),
        "critical_high_gain": float(crossing_high) if crossing_high is not None else float("nan"),
        "num_scan_gains": float(len(gains)),
    }


def _estimate_gain_from_normalized_weight(
    model: Any,
    weight: torch.Tensor,
    normalized: torch.Tensor,
    driver_input: torch.Tensor | Any,
    *,
    lyapunov_fn: Callable[[Any, Any], float],
    critical_target: float,
    gain_min: float | None,
    gain_max: float | None,
    refine_steps: int,
    refine_tol: float,
    eps: float,
) -> dict[str, float]:
    _copy_tensor_inplace(weight, normalized)
    lambda_unit = _evaluate_lyapunov(model, driver_input, lyapunov_fn)
    estimated_gain = math.exp(float(critical_target) - lambda_unit) if math.isfinite(lambda_unit) else 1.0
    estimated_gain = _clamp_gain(estimated_gain, gain_min, gain_max)
    lambda_refined = float("nan")
    calibration_steps = 0
    for _ in range(max(0, int(refine_steps))):
        _copy_tensor_inplace(weight, normalized * float(estimated_gain))
        lambda_refined = _evaluate_lyapunov(model, driver_input, lyapunov_fn)
        calibration_steps += 1
        if not math.isfinite(lambda_refined):
            break
        corrected_gain = float(estimated_gain) * math.exp(float(critical_target) - float(lambda_refined))
        corrected_gain = _clamp_gain(corrected_gain, gain_min, gain_max)
        if abs(math.log(max(corrected_gain, eps) / max(float(estimated_gain), eps))) <= float(refine_tol):
            estimated_gain = corrected_gain
            break
        estimated_gain = corrected_gain
    _copy_tensor_inplace(weight, normalized * float(estimated_gain))
    return {
        "estimated_gain": float(estimated_gain),
        "lambda_unit": float(lambda_unit),
        "lambda_refined": float(lambda_refined),
        "critical_target": float(critical_target),
        "refine_steps": float(int(refine_steps)),
        "calibration_steps": float(calibration_steps),
    }


def _select_logfit_pair(points: list[tuple[float, float]], eps: float) -> tuple[tuple[float, float], tuple[float, float]] | None:
    valid = [(float(log_gain), float(error)) for log_gain, error in points if math.isfinite(log_gain) and math.isfinite(error)]
    if len(valid) < 2:
        return None

    bracket_pair: tuple[tuple[float, float], tuple[float, float]] | None = None
    bracket_width = float("inf")
    for index, left in enumerate(valid):
        for right in valid[index + 1 :]:
            left_error = float(left[1])
            right_error = float(right[1])
            width = abs(float(right[0]) - float(left[0]))
            if width <= float(eps):
                continue
            if left_error == 0.0 or right_error == 0.0 or left_error * right_error < 0.0:
                if width < bracket_width:
                    bracket_pair = (left, right)
                    bracket_width = width
    if bracket_pair is not None:
        return bracket_pair

    ordered = sorted(valid, key=lambda item: abs(float(item[1])))
    first = ordered[0]
    for candidate in ordered[1:]:
        if abs(float(candidate[0]) - float(first[0])) > float(eps):
            return first, candidate
    return valid[0], valid[1]


def _estimate_gain_from_two_point_logfit(
    model: Any,
    weight: torch.Tensor,
    normalized: torch.Tensor,
    driver_input: torch.Tensor | Any,
    *,
    lyapunov_fn: Callable[[Any, Any], float],
    critical_target: float,
    gain_min: float | None,
    gain_max: float | None,
    slope_floor: float,
    min_log_probe: float,
    eps: float,
) -> dict[str, float]:
    target = float(critical_target)
    hidden_size = int(getattr(model, "hidden_size", weight.shape[-1])) if weight.ndim >= 2 else int(weight.shape[0])
    use_adaptive_probe = bool(weight.ndim == 2 and int(weight.shape[0]) != int(hidden_size))
    min_probe_response = max(5e-2, float(slope_floor) * max(float(min_log_probe), 1.0))
    calibration_tol = max(1e-2, 0.5 * float(min_probe_response))
    max_probe_steps = 6
    max_secant_steps = 4
    probe_growth = 2.0

    _copy_tensor_inplace(weight, normalized)
    lambda_unit = _evaluate_lyapunov(model, driver_input, lyapunov_fn)
    if not math.isfinite(lambda_unit):
        estimated_gain = _clamp_gain(1.0, gain_min, gain_max)
        _copy_tensor_inplace(weight, normalized * float(estimated_gain))
        return {
            "estimated_gain": float(estimated_gain),
            "lambda_unit": float(lambda_unit),
            "probe_gain": float(estimated_gain),
            "lambda_probe": float("nan"),
            "logfit_slope": float("nan"),
            "critical_target": float(target),
            "min_log_probe": float(min_log_probe),
            "normalized_operator_norm": float("nan"),
            "lambda_estimated": float("nan"),
            "probe_evals": 0.0,
            "calibration_steps": 0.0,
        }

    unit_error = float(lambda_unit) - float(target)
    if not use_adaptive_probe:
        probe_gain = math.exp(float(target) - float(lambda_unit))
        probe_gain = _clamp_gain(probe_gain, gain_min, gain_max)

        log_probe = math.log(max(float(probe_gain), eps))
        if abs(log_probe) < float(min_log_probe):
            direction = 1.0 if float(target) >= float(lambda_unit) else -1.0
            adjusted_probe = math.exp(direction * float(min_log_probe))
            probe_gain = _clamp_gain(adjusted_probe, gain_min, gain_max)
            log_probe = math.log(max(float(probe_gain), eps))

        _copy_tensor_inplace(weight, normalized * float(probe_gain))
        lambda_probe = _evaluate_lyapunov(model, driver_input, lyapunov_fn)

        local_slope = 1.0
        if math.isfinite(lambda_unit) and math.isfinite(lambda_probe) and abs(log_probe) > eps:
            local_slope = (float(lambda_probe) - float(lambda_unit)) / float(log_probe)
        if not math.isfinite(local_slope) or abs(float(local_slope)) < float(slope_floor):
            local_slope = 1.0

        estimated_gain = 1.0
        if math.isfinite(lambda_unit):
            estimated_gain = math.exp((float(target) - float(lambda_unit)) / float(local_slope))
        estimated_gain = _clamp_gain(estimated_gain, gain_min, gain_max)
        _copy_tensor_inplace(weight, normalized * float(estimated_gain))
        lambda_estimated = _evaluate_lyapunov(model, driver_input, lyapunov_fn)
        return {
            "estimated_gain": float(estimated_gain),
            "lambda_unit": float(lambda_unit),
            "probe_gain": float(probe_gain),
            "lambda_probe": float(lambda_probe),
            "logfit_slope": float(local_slope),
            "critical_target": float(target),
            "min_log_probe": float(min_log_probe),
            "lambda_estimated": float(lambda_estimated),
            "probe_evals": 1.0,
            "calibration_steps": 0.0,
        }

    direction = 1.0 if unit_error <= 0.0 else -1.0
    initial_log_probe = float(target) - float(lambda_unit)
    if abs(initial_log_probe) < float(min_log_probe):
        initial_log_probe = direction * float(min_log_probe)
    initial_log_probe = _clamp_log_gain(initial_log_probe, gain_min, gain_max, eps)

    probe_gain = math.exp(initial_log_probe)
    lambda_probe = float("nan")
    probe_error = float("nan")
    points: list[tuple[float, float]] = [(0.0, unit_error)]
    log_probe = float(initial_log_probe)
    probe_evals = 0
    for _ in range(max_probe_steps):
        probe_gain = _clamp_gain(math.exp(log_probe), gain_min, gain_max)
        log_probe = math.log(max(float(probe_gain), float(eps)))
        _copy_tensor_inplace(weight, normalized * float(probe_gain))
        lambda_probe = _evaluate_lyapunov(model, driver_input, lyapunov_fn)
        probe_error = float(lambda_probe) - float(target) if math.isfinite(lambda_probe) else float("nan")
        points.append((log_probe, probe_error))
        probe_evals += 1
        if not math.isfinite(probe_error):
            break
        if probe_error == 0.0 or unit_error == 0.0 or probe_error * unit_error < 0.0:
            break
        if abs(probe_error - unit_error) >= float(min_probe_response):
            break
        expanded_step = max(abs(log_probe) * float(probe_growth), float(min_log_probe), math.log(2.0))
        next_log_probe = _clamp_log_gain(log_probe + direction * expanded_step, gain_min, gain_max, eps)
        if abs(next_log_probe - log_probe) <= float(eps):
            break
        log_probe = next_log_probe

    pair = _select_logfit_pair(points, eps=eps)
    local_slope = 1.0
    estimated_log_gain = 0.0
    if pair is not None:
        left, right = pair
        delta_log = float(right[0]) - float(left[0])
        delta_error = float(right[1]) - float(left[1])
        if abs(delta_log) > float(eps):
            local_slope = float(delta_error) / float(delta_log)
        if (
            math.isfinite(local_slope)
            and abs(float(local_slope)) >= float(slope_floor)
            and math.isfinite(delta_error)
            and abs(float(delta_error)) > float(eps)
        ):
            estimated_log_gain = float(right[0]) - float(right[1]) * float(delta_log) / float(delta_error)
        else:
            estimated_log_gain = -float(unit_error)
    else:
        estimated_log_gain = -float(unit_error)
    if not math.isfinite(local_slope) or abs(float(local_slope)) < float(slope_floor):
        local_slope = 1.0
    estimated_log_gain = _clamp_log_gain(estimated_log_gain, gain_min, gain_max, eps)

    lambda_estimated = float("nan")
    calibration_steps = 0
    for _ in range(max_secant_steps):
        estimated_gain = _clamp_gain(math.exp(estimated_log_gain), gain_min, gain_max)
        estimated_log_gain = math.log(max(float(estimated_gain), float(eps)))
        _copy_tensor_inplace(weight, normalized * float(estimated_gain))
        lambda_estimated = _evaluate_lyapunov(model, driver_input, lyapunov_fn)
        estimated_error = float(lambda_estimated) - float(target) if math.isfinite(lambda_estimated) else float("nan")
        points.append((estimated_log_gain, estimated_error))
        calibration_steps += 1
        if not math.isfinite(estimated_error) or abs(float(estimated_error)) <= float(calibration_tol):
            break
        pair = _select_logfit_pair(points, eps=eps)
        if pair is None:
            break
        left, right = pair
        delta_log = float(right[0]) - float(left[0])
        delta_error = float(right[1]) - float(left[1])
        if abs(delta_log) <= float(eps) or not math.isfinite(delta_error) or abs(delta_error) <= float(eps):
            break
        next_log_gain = float(right[0]) - float(right[1]) * float(delta_log) / float(delta_error)
        next_log_gain = _clamp_log_gain(next_log_gain, gain_min, gain_max, eps)
        if abs(next_log_gain - estimated_log_gain) <= float(eps):
            break
        estimated_log_gain = next_log_gain

    estimated_gain = _clamp_gain(math.exp(estimated_log_gain), gain_min, gain_max)
    _copy_tensor_inplace(weight, normalized * float(estimated_gain))
    return {
        "estimated_gain": float(estimated_gain),
        "lambda_unit": float(lambda_unit),
        "probe_gain": float(probe_gain),
        "lambda_probe": float(lambda_probe),
        "logfit_slope": float(local_slope),
        "critical_target": float(target),
        "min_log_probe": float(min_log_probe),
        "lambda_estimated": float(lambda_estimated),
        "probe_evals": float(probe_evals),
        "calibration_steps": float(calibration_steps),
    }


def matrix_operator_norm(weight: torch.Tensor, eps: float = 1e-8) -> float:
    if weight.ndim != 2:
        raise ValueError(f"Expected a 2D recurrent matrix, got shape {tuple(weight.shape)}.")
    sigma = torch.linalg.svdvals(weight.detach().to(dtype=torch.float64))
    value = float(sigma[0].item()) if sigma.numel() else float("nan")
    if not math.isfinite(value) or value <= eps:
        return float(eps)
    return value


def conv_operator_norm(
    weight: torch.Tensor,
    input_shape: tuple[int, int, int, int],
    *,
    padding: int,
    iterations: int = 20,
    eps: float = 1e-8,
) -> float:
    if len(input_shape) != 4:
        raise ValueError(f"Expected NCHW input_shape, got {input_shape}.")
    if weight.ndim != 4:
        raise ValueError(f"Expected a 4D convolution kernel, got shape {tuple(weight.shape)}.")

    device = weight.device
    kernel = weight.detach().to(dtype=torch.float64)
    x = torch.randn(input_shape, dtype=torch.float64, device=device)
    x = x / torch.clamp(torch.linalg.vector_norm(x), min=eps)

    sigma = float("nan")
    for _ in range(max(1, int(iterations))):
        y = F.conv2d(x, kernel, padding=padding)
        y_norm = torch.linalg.vector_norm(y)
        if not torch.isfinite(y_norm) or float(y_norm.item()) <= eps:
            return float(eps)
        y = y / y_norm
        x = F.conv_transpose2d(y, kernel, padding=padding)
        x_norm = torch.linalg.vector_norm(x)
        if not torch.isfinite(x_norm) or float(x_norm.item()) <= eps:
            return float(eps)
        x = x / x_norm
        sigma = float(torch.sum(y * F.conv2d(x, kernel, padding=padding)).item())

    if not math.isfinite(sigma) or sigma <= eps:
        return float(eps)
    return float(sigma)


def infer_conv_hidden_shape(model: Any, driver_input: torch.Tensor | Any) -> tuple[int, int, int, int]:
    device = getattr(model, "device", None)
    driver = torch.as_tensor(driver_input, dtype=torch.float32, device=device)
    if driver.ndim == 3:
        driver = driver.unsqueeze(0)

    encoder = getattr(model, "encoder", None)
    if encoder is not None:
        with torch.no_grad():
            encoded = encoder(driver)
    else:
        encoded = driver

    hidden = int(getattr(model, "hidden_size"))
    return (1, hidden, int(encoded.shape[2]), int(encoded.shape[3]))


def estimate_rnn_gain_from_unit_lyapunov(
    model: Any,
    driver_input: torch.Tensor | Any,
    *,
    lyapunov_fn: Callable[[Any, Any], float],
    critical_target: float = 0.0,
    gain_min: float | None = None,
    gain_max: float | None = None,
    refine_steps: int = 0,
    refine_tol: float = 1e-3,
    eps: float = 1e-8,
) -> dict[str, float]:
    weight = getattr(model, "W_hh")
    if not torch.is_tensor(weight):
        raise TypeError("model.W_hh must be a torch.Tensor for unit-Lyapunov gain estimation.")

    op_norm = matrix_operator_norm(weight, eps=eps)
    normalized = weight.detach() / max(op_norm, eps)
    result = _estimate_gain_from_normalized_weight(
        model,
        weight,
        normalized,
        driver_input,
        lyapunov_fn=lyapunov_fn,
        critical_target=float(critical_target),
        gain_min=gain_min,
        gain_max=gain_max,
        refine_steps=int(refine_steps),
        refine_tol=float(refine_tol),
        eps=eps,
    )
    result["normalized_operator_norm"] = float(op_norm)
    return result


def estimate_rnn_gain_from_two_point_logfit(
    model: Any,
    driver_input: torch.Tensor | Any,
    *,
    lyapunov_fn: Callable[[Any, Any], float],
    critical_target: float = 0.0,
    gain_min: float | None = None,
    gain_max: float | None = None,
    refine_steps: int = 0,
    refine_tol: float = 1e-3,
    slope_floor: float = 1e-2,
    min_log_probe: float = 5e-2,
    eps: float = 1e-8,
) -> dict[str, float]:
    weight = getattr(model, "W_hh")
    if not torch.is_tensor(weight):
        raise TypeError("model.W_hh must be a torch.Tensor for two-point log-fit gain estimation.")

    op_norm = matrix_operator_norm(weight, eps=eps)
    normalized = weight.detach() / max(op_norm, eps)
    result = _estimate_gain_from_two_point_logfit(
        model,
        weight,
        normalized,
        driver_input,
        lyapunov_fn=lyapunov_fn,
        critical_target=float(critical_target),
        gain_min=gain_min,
        gain_max=gain_max,
        slope_floor=float(slope_floor),
        min_log_probe=float(min_log_probe),
        eps=eps,
    )
    result["normalized_operator_norm"] = float(op_norm)
    return result


def estimate_conv_gain_from_two_point_logfit(
    model: Any,
    driver_input: torch.Tensor | Any,
    *,
    lyapunov_fn: Callable[[Any, Any], float],
    critical_target: float = 0.0,
    gain_min: float | None = None,
    gain_max: float | None = None,
    refine_steps: int = 0,
    refine_tol: float = 1e-3,
    slope_floor: float = 1e-2,
    min_log_probe: float = 5e-2,
    power_iterations: int = 20,
    eps: float = 1e-8,
) -> dict[str, float]:
    weight = getattr(model, "W_hh")
    if not torch.is_tensor(weight):
        raise TypeError("model.W_hh must be a torch.Tensor for two-point log-fit gain estimation.")

    hidden_shape = infer_conv_hidden_shape(model, driver_input)
    padding = int(getattr(model, "padding", 0))
    op_norm = conv_operator_norm(
        weight,
        hidden_shape,
        padding=padding,
        iterations=power_iterations,
        eps=eps,
    )
    normalized = weight.detach() / max(op_norm, eps)
    result = _estimate_gain_from_two_point_logfit(
        model,
        weight,
        normalized,
        driver_input,
        lyapunov_fn=lyapunov_fn,
        critical_target=float(critical_target),
        gain_min=gain_min,
        gain_max=gain_max,
        slope_floor=float(slope_floor),
        min_log_probe=float(min_log_probe),
        eps=eps,
    )
    result["normalized_operator_norm"] = float(op_norm)
    return result


def estimate_conv_gain_from_unit_lyapunov(
    model: Any,
    driver_input: torch.Tensor | Any,
    *,
    lyapunov_fn: Callable[[Any, Any], float],
    critical_target: float = 0.0,
    gain_min: float | None = None,
    gain_max: float | None = None,
    refine_steps: int = 0,
    refine_tol: float = 1e-3,
    power_iterations: int = 20,
    eps: float = 1e-8,
) -> dict[str, float]:
    weight = getattr(model, "W_hh")
    if not torch.is_tensor(weight):
        raise TypeError("model.W_hh must be a torch.Tensor for unit-Lyapunov gain estimation.")

    hidden_shape = infer_conv_hidden_shape(model, driver_input)
    padding = int(getattr(model, "padding", 0))
    op_norm = conv_operator_norm(
        weight,
        hidden_shape,
        padding=padding,
        iterations=power_iterations,
        eps=eps,
    )
    normalized = weight.detach() / max(op_norm, eps)
    result = _estimate_gain_from_normalized_weight(
        model,
        weight,
        normalized,
        driver_input,
        lyapunov_fn=lyapunov_fn,
        critical_target=float(critical_target),
        gain_min=gain_min,
        gain_max=gain_max,
        refine_steps=int(refine_steps),
        refine_tol=float(refine_tol),
        eps=eps,
    )
    result["normalized_operator_norm"] = float(op_norm)
    return result
