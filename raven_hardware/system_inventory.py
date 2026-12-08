"""Read-only host inventory. Missing privileges/tools are reported, not guessed."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _memory_bytes() -> tuple[int | None, int | None]:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return int(vm.total), int(vm.available)
    except ImportError:
        pass
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys), int(status.ullAvailPhys)
        except (AttributeError, OSError):
            pass
    elif hasattr(os, "sysconf"):
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            free = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
            return int(total), int(free)
        except (ValueError, OSError):
            pass
    return None, None


def _gpu_inventory() -> dict[str, Any]:
    try:
        import torch
        if torch.cuda.is_available():
            return {"status": "available", "backend": "CUDA", "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return {"status": "available", "backend": "MPS", "devices": ["Apple MPS"]}
        torch_status = "cuda_unavailable"
    except ImportError:
        torch_status = "not_checked_torch_unavailable"
    executable = shutil.which("nvidia-smi")
    if executable:
        try:
            result = subprocess.run([executable, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=3, check=False)
            if result.returncode == 0:
                devices = [line.strip() for line in result.stdout.splitlines() if line.strip()]
                if devices:
                    return {"status": "detected_cuda_unavailable", "backend": None, "devices": devices, "torch_status": torch_status}
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {"status": "not_detected_by_available_probes", "backend": None, "devices": [], "torch_status": torch_status}


def _disk_inventory(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    target = Path(path or Path.cwd()).resolve()
    try:
        usage = shutil.disk_usage(target)
        return {"path": str(target), "total_bytes": usage.total, "free_bytes": usage.free, "status": "available"}
    except OSError as exc:
        return {"path": str(target), "status": "unavailable", "error": str(exc)}


def collect_system_inventory(disk_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Collect host facts without probing sensor buses or opening device ports."""
    total, available = _memory_bytes()
    try:
        import psutil
        logical = psutil.cpu_count(logical=True)
        physical = psutil.cpu_count(logical=False)
    except ImportError:
        logical = os.cpu_count()
        physical = None
    return {
        "os": {"system": platform.system(), "release": platform.release(), "version": platform.version(), "platform": platform.platform()},
        "cpu": {"model": platform.processor() or None, "logical_cores": logical, "physical_cores": physical},
        "memory": {"total_bytes": total, "available_bytes": available},
        "gpu": _gpu_inventory(),
        "python": {"version": platform.python_version(), "executable": sys.executable},
        "ros": {"distribution": os.environ.get("ROS_DISTRO"), "status": "environment_variable_detected" if os.environ.get("ROS_DISTRO") else "not_detected"},
        "disk": _disk_inventory(disk_path),
    }
