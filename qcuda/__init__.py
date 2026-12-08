"""Fused CUDA C++ extension loader for QuatSV (zero temporary VRAM allocation, in-place butterfly kernels)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_EXT = None
_ERR: str | None = None


def _vcvars_bat() -> Path | None:
    pf = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = Path(pf) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.exists():
        out = subprocess.run(
            [str(vswhere), "-latest", "-products", "*", "-requires",
             "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
            capture_output=True, text=True,
        ).stdout.strip()
        if out:
            bat = Path(out) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if bat.exists():
                return bat
    return None


def _import_msvc_env() -> None:
    if shutil.which("cl"):
        return
    bat = _vcvars_bat()
    if bat is None:
        raise RuntimeError("MSVC cl.exe not found")
    out = subprocess.run(f'cmd /c "call "{bat}" >nul 2>&1 && set"', capture_output=True, text=True,
                         errors="replace").stdout
    for line in out.splitlines():
        k, sep, v = line.partition("=")
        if sep and k:
            os.environ[k] = v
    os.environ["DISTUTILS_USE_SDK"] = "1"
    os.environ["MSSdk"] = "1"


def load(verbose: bool = False):
    global _EXT, _ERR
    if _EXT is not None:
        return _EXT
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    try:
        from torch.utils.cpp_extension import load as jit_load
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        cflags, cuflags = [], ["-O3", "--expt-relaxed-constexpr"]
        if sys.platform == "win32":
            _import_msvc_env()
            os.environ["VSLANG"] = "1033"
            cflags += ["/O2", "/std:c++17"]
            cuflags += ["-allow-unsupported-compiler", "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"]
        else:
            cflags += ["-O3", "-std=c++17"]
        build = _HERE / "_build"
        build.mkdir(exist_ok=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Error checking compiler version")
            _EXT = jit_load(
                name=f"qsv_cuda_v3_sm{major}{minor}",
                sources=[str(_HERE / "qsv_ext.cpp"), str(_HERE / "qsv_kernels.cu"), str(_HERE / "qscan_kernels.cu")],
                extra_cflags=cflags,
                extra_cuda_cflags=cuflags,
                build_directory=str(build),
                verbose=verbose,
            )
    except Exception as e:
        _ERR = f"{type(e).__name__}: {e}"
        raise
    return _EXT


def available() -> bool:
    if _EXT is not None:
        return True
    if _ERR is not None or not torch.cuda.is_available():
        return False
    try:
        load()
        return True
    except Exception:
        return False
