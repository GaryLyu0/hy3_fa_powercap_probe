from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any


@dataclass(frozen=True)
class FeatureStatus:
    available: bool
    value: Any = None
    reason: str | None = None
    next_action: str | None = None


def collect_environment(gpu_index: int = 0) -> dict[str, Any]:
    env: dict[str, Any] = {
        "os": platform.platform(),
        "python": sys.version,
        "python_executable": sys.executable,
        "hostname": platform.node(),
        "administrator": _admin_status(),
        "disk_free_bytes": shutil.disk_usage(Path.cwd()).free,
        "packages": {
            "torch": _package_version("torch"),
            "flash_attn": _package_version("flash-attn"),
            "pynvml": _package_version("pynvml"),
        },
        "tools": {
            "nsys": _tool_version("nsys"),
            "ncu": _tool_version("ncu"),
        },
        "cuda": _torch_cuda_status(gpu_index),
        "nvml": _nvml_status(gpu_index),
    }
    return env


def write_environment(path: Path, gpu_index: int = 0) -> dict[str, Any]:
    env = collect_environment(gpu_index)
    path.write_text(json.dumps(env, indent=2, sort_keys=True), encoding="utf-8")
    return env


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _tool_version(tool: str) -> dict[str, Any]:
    exe = shutil.which(tool)
    if exe is None:
        return asdict(FeatureStatus(False, reason=f"{tool} not found on PATH", next_action=f"Install NVIDIA {tool}."))
    try:
        completed = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=15, check=False)
        return asdict(FeatureStatus(True, value=(completed.stdout or completed.stderr).strip()))
    except Exception as exc:
        return asdict(FeatureStatus(False, reason=repr(exc), next_action=f"Run {tool} --version manually."))


def _torch_cuda_status(gpu_index: int) -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return asdict(FeatureStatus(False, reason=f"torch import failed: {exc!r}", next_action="Install CUDA-enabled PyTorch."))
    try:
        if not torch.cuda.is_available():
            return asdict(FeatureStatus(False, reason="torch.cuda.is_available() is false", next_action="Check driver and CUDA PyTorch build."))
        props = torch.cuda.get_device_properties(gpu_index)
        return asdict(
            FeatureStatus(
                True,
                value={
                    "runtime_version": torch.version.cuda,
                    "driver_version": getattr(torch._C, "_cuda_getDriverVersion", lambda: None)(),
                    "gpu_name": props.name,
                    "compute_capability": f"{props.major}.{props.minor}",
                    "total_memory_bytes": props.total_memory,
                },
            )
        )
    except Exception as exc:
        return asdict(FeatureStatus(False, reason=repr(exc), next_action="Run lab preflight on the target workstation."))


def _nvml_status(gpu_index: int) -> dict[str, Any]:
    try:
        import pynvml  # type: ignore
    except Exception as exc:
        return asdict(FeatureStatus(False, reason=f"pynvml import failed: {exc!r}", next_action="Install pynvml or NVIDIA ML bindings."))
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        power_constraints = _optional(lambda: pynvml.nvmlDeviceGetPowerManagementLimitConstraints(handle))
        current_limit = _optional(lambda: pynvml.nvmlDeviceGetEnforcedPowerLimit(handle))
        default_limit = _optional(lambda: pynvml.nvmlDeviceGetPowerManagementDefaultLimit(handle))
        value = {
            "driver_version": pynvml.nvmlSystemGetDriverVersion().decode(errors="replace"),
            "gpu_name": pynvml.nvmlDeviceGetName(handle).decode(errors="replace"),
            "uuid": pynvml.nvmlDeviceGetUUID(handle).decode(errors="replace"),
            "power_limit_constraints_watts": None
            if power_constraints is None
            else [power_constraints[0] / 1000, power_constraints[1] / 1000],
            "current_power_limit_watts": None if current_limit is None else current_limit / 1000,
            "default_power_limit_watts": None if default_limit is None else default_limit / 1000,
            "temperature_c": _optional(lambda: pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)),
            "fan_speed_pct": _optional(lambda: pynvml.nvmlDeviceGetFanSpeed(handle)),
            "graphics_clock_mhz": _optional(lambda: pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_GRAPHICS)),
            "sm_clock_mhz": _optional(lambda: pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)),
            "memory_clock_mhz": _optional(lambda: pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)),
            "pstate": _optional(lambda: f"P{pynvml.nvmlDeviceGetPerformanceState(handle)}"),
        }
        return asdict(FeatureStatus(True, value=value))
    except Exception as exc:
        return asdict(FeatureStatus(False, reason=repr(exc), next_action="Check driver, GPU index and privileges."))
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _optional(fn):
    try:
        return fn()
    except Exception:
        return None


def _admin_status() -> dict[str, Any]:
    if os.name == "nt":
        try:
            import ctypes

            return asdict(FeatureStatus(bool(ctypes.windll.shell32.IsUserAnAdmin())))
        except Exception as exc:
            return asdict(FeatureStatus(False, reason=repr(exc)))
    return asdict(FeatureStatus(os.geteuid() == 0 if hasattr(os, "geteuid") else False))
