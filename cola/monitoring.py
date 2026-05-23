"""Weights & Biases helpers shared by the task runners."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch


def _coalesce_str(*values: Any) -> str | None:
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return None


def _parse_tags(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw_items = value.replace(";", ",").split(",")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        raw_items = value
    else:
        raw_items = [value]
    seen: set[str] = set()
    tags: list[str] = []
    for item in raw_items:
        tag = str(item).strip()
        if not tag or tag in seen:
            continue
        seen.add(tag)
        tags.append(tag)
    return tags


def _find_git_root() -> Path | None:
    starts = [Path.cwd().resolve(), Path(__file__).resolve()]
    for start in starts:
        for cand in (start, *start.parents):
            if (cand / ".git").exists():
                return cand
    return None


def _collect_git_info() -> dict[str, Any]:
    git_root = _find_git_root()
    git_commit = None
    git_dirty = None
    if git_root is not None:
        try:
            git_commit = (
                subprocess.check_output(
                    ["git", "rev-parse", "HEAD"],
                    cwd=str(git_root),
                    text=True,
                    stderr=subprocess.DEVNULL,
                )
                .strip()
            )
            git_dirty = bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"],
                    cwd=str(git_root),
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
            )
        except Exception:
            git_commit = None
            git_dirty = None
    return {
        "git_root": None if git_root is None else str(git_root),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }


def _sanitize(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        if value.numel() == 1:
            scalar = float(value.detach().cpu().item())
            return scalar if math.isfinite(scalar) else None
        return value.detach().cpu().tolist()
    if isinstance(value, Mapping):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_sanitize(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _sanitize(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return _sanitize(value.tolist())
        except Exception:
            pass
    try:
        json.dumps(value)
        return value
    except Exception:
        return str(value)


class WandbLogger:
    def __init__(
        self,
        log_dir: str | Path | None,
        *,
        enabled: bool = True,
        project: str | None = None,
        entity: str | None = None,
        name: str | None = None,
        group: str | None = None,
        job_type: str | None = None,
        tags: Sequence[str] | str | None = None,
        notes: str | None = None,
        mode: str | None = None,
        config: Mapping[str, Any] | None = None,
        env_info: Mapping[str, Any] | None = None,
        save_code: bool = True,
    ) -> None:
        self.log_dir = None if log_dir is None else Path(log_dir)
        self.run = None
        self.enabled = False
        self.error: Exception | None = None
        self.git_info = _collect_git_info()
        if not enabled or self.log_dir is None:
            return
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            import wandb

            config_payload: dict[str, Any] = {}
            if config:
                config_payload.update(_sanitize(config))
            if env_info:
                config_payload.setdefault("environment", _sanitize(env_info))
            if self.git_info.get("git_commit") is not None:
                config_payload.setdefault("git_commit", self.git_info["git_commit"])
            if self.git_info.get("git_dirty") is not None:
                config_payload.setdefault("git_dirty", self.git_info["git_dirty"])

            tags_merged = _parse_tags(tags)
            tags_merged.extend(_parse_tags(os.environ.get("WANDB_TAGS")))
            tags_merged = _parse_tags(tags_merged)

            self.run = wandb.init(
                entity=_coalesce_str(entity, os.environ.get("WANDB_ENTITY")),
                project=_coalesce_str(project, os.environ.get("WANDB_PROJECT"), "COLA"),
                dir=str(self.log_dir),
                name=_coalesce_str(name, os.environ.get("WANDB_NAME")),
                notes=_coalesce_str(notes, os.environ.get("WANDB_NOTES")),
                tags=tags_merged or None,
                config=config_payload or None,
                group=_coalesce_str(group, os.environ.get("WANDB_RUN_GROUP"), os.environ.get("WANDB_GROUP")),
                job_type=_coalesce_str(job_type, os.environ.get("WANDB_JOB_TYPE")),
                mode=_coalesce_str(mode, os.environ.get("WANDB_MODE")),
                save_code=bool(save_code),
                reinit="finish_previous",
            )
            if self.run is None:
                return
            self.enabled = True
            for key in ("git_commit", "git_dirty", "git_root"):
                value = self.git_info.get(key)
                if value is not None:
                    self.run.summary[key] = value
            self.run.summary["local_wandb_dir"] = str(self.log_dir)
            if save_code and self.git_info.get("git_root"):
                try:
                    self.run.log_code(root=str(self.git_info["git_root"]))
                except Exception:
                    pass
            self.add_scalar("session/active", 1.0, 0)
        except Exception as exc:  # pragma: no cover - depends on local env/login
            self.error = exc

    @classmethod
    def from_args(
        cls,
        log_dir: str | Path | None,
        *,
        args: Any | None = None,
        config: Mapping[str, Any] | None = None,
        env_info: Mapping[str, Any] | None = None,
        default_name: str | None = None,
        default_group: str | None = None,
        default_job_type: str | None = None,
        default_tags: Sequence[str] | None = None,
    ) -> "WandbLogger":
        enabled = True
        project = None
        entity = None
        name = default_name
        group = default_group
        job_type = default_job_type
        tags = list(default_tags or [])
        notes = None
        mode = None
        save_code = True
        if args is not None:
            enabled = not (
                bool(getattr(args, "no_wandb", False))
                or bool(getattr(args, "no_tensorboard", False))
            )
            project = getattr(args, "wandb_project", None)
            entity = getattr(args, "wandb_entity", None)
            name = _coalesce_str(getattr(args, "wandb_run_name", None), default_name)
            group = _coalesce_str(getattr(args, "wandb_group", None), default_group)
            job_type = _coalesce_str(getattr(args, "wandb_job_type", None), default_job_type)
            tags.extend(_parse_tags(getattr(args, "wandb_tags", None)))
            notes = getattr(args, "wandb_notes", None)
            mode = getattr(args, "wandb_mode", None)
            save_code = not bool(getattr(args, "no_wandb_save_code", False))
        return cls(
            log_dir,
            enabled=enabled,
            project=project,
            entity=entity,
            name=name,
            group=group,
            job_type=job_type,
            tags=tags,
            notes=notes,
            mode=mode,
            config=config,
            env_info=env_info,
            save_code=save_code,
        )

    def add_scalar(self, tag: str, value: Any, step: int) -> None:
        if not self.enabled or self.run is None:
            return
        try:
            scalar = float(value)
        except Exception:
            return
        if not math.isfinite(scalar):
            return
        self.run.log({str(tag): scalar}, step=int(step))

    def add_scalars(self, prefix: str, scalars: Mapping[str, Any], step: int) -> None:
        if not self.enabled or self.run is None:
            return
        safe_prefix = str(prefix).strip("/").replace(" ", "_")
        payload: dict[str, float] = {}
        for key, value in scalars.items():
            if value is None:
                continue
            try:
                scalar = float(value)
            except Exception:
                continue
            if not math.isfinite(scalar):
                continue
            payload[f"{safe_prefix}/{key}"] = scalar
        if payload:
            self.run.log(payload, step=int(step))

    def add_text(self, tag: str, text: str, step: int = 0) -> None:
        del step
        if not self.enabled or self.run is None:
            return
        self.run.summary[str(tag)] = str(text)

    def add_json(self, tag: str, payload: Mapping[str, Any], step: int = 0) -> None:
        del step
        if not self.enabled or self.run is None:
            return
        clean_payload = _sanitize(payload)
        if str(tag) == "run_config":
            try:
                self.run.config.update(clean_payload, allow_val_change=True)
                return
            except Exception:
                pass
        self.run.summary[str(tag)] = clean_payload

    def flush(self) -> None:
        return

    def close(self) -> None:
        if self.run is not None:
            try:
                self.run.finish()
            except Exception:
                pass
        self.run = None


TensorBoardLogger = WandbLogger
