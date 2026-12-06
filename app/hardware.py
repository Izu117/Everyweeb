"""Hardware probe and automatic NVIDIA GTX/RTX profile selection."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
import subprocess
import sys

from app.profiles import (
    PROFILES,
    TORCH_CPU,
    TORCH_CU124,
    TORCH_CU128,
    HardwareProfile,
)
from app.runtime import load_local_config, save_local_config


@dataclass(frozen=True)
class GpuInfo:
    name: str
    vram_total_mb: int
    vram_used_mb: int
    driver_version: str
    compute_capability: tuple[int, int] | None

    @property
    def driver_major(self) -> int:
        match = re.match(r"(\d+)", self.driver_version or "")
        return int(match.group(1)) if match else 0


def _parse_cc(raw: str | None) -> tuple[int, int] | None:
    if not raw:
        return None
    match = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", raw)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def infer_cc_from_name(gpu_name: str) -> tuple[int, int] | None:
    """Fallback compute-capability estimate when nvidia-smi lacks compute_cap."""
    upper = (gpu_name or "").upper()
    if any(token in upper for token in ("RTX 50", "RTX PRO 6000", "B100", "B200")):
        return (12, 0)
    if any(token in upper for token in ("RTX 40", "L40", "L4 ")):
        return (8, 9)
    if any(token in upper for token in ("RTX 30", "A40", "A10", "A6000")):
        return (8, 6)
    if any(token in upper for token in ("RTX 20", "GTX 16", "T4", "QUADRO RTX")):
        return (7, 5)
    if any(token in upper for token in ("GTX 10", "GT 10", "TITAN X", "P40", "P100")):
        return (6, 1)
    return None


def probe_nvidia_smi() -> GpuInfo | None:
    """Query GPU name, VRAM, driver, and compute capability via nvidia-smi."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    fields = "name,memory.total,memory.used,driver_version,compute_cap"
    try:
        output = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
    except (OSError, subprocess.SubprocessError):
        # Older drivers may not recognize compute_cap; retry without it.
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
                stderr=subprocess.DEVNULL,
                creationflags=flags,
            )
        except (OSError, subprocess.SubprocessError):
            return None

    best: GpuInfo | None = None
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            total = int(float(parts[1]))
            used = int(float(parts[2]))
        except ValueError:
            continue
        cc = _parse_cc(parts[4]) if len(parts) >= 5 else None
        if cc is None:
            cc = infer_cc_from_name(parts[0])
        candidate = GpuInfo(
            name=parts[0],
            vram_total_mb=total,
            vram_used_mb=used,
            driver_version=parts[3],
            compute_capability=cc,
        )
        if best is None or candidate.vram_total_mb > best.vram_total_mb:
            best = candidate
    return best


def probe_torch_gpu() -> GpuInfo | None:
    """Fallback GPU probe using PyTorch if already installed."""
    try:
        import torch
    except Exception:
        return None
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        return None
    props = torch.cuda.get_device_properties(0)
    cc = torch.cuda.get_device_capability(0)
    total = int(props.total_memory // (1024 * 1024))
    return GpuInfo(
        name=props.name,
        vram_total_mb=total,
        vram_used_mb=0,
        driver_version="",
        compute_capability=(int(cc[0]), int(cc[1])),
    )


def select_profile(
    gpu: GpuInfo | None,
    *,
    override_profile: str = "auto",
    override_backend: str = "auto",
) -> HardwareProfile:
    """Resolve the safest, fastest runtime profile for the detected GPU."""
    if override_profile != "auto":
        if override_profile not in PROFILES:
            raise ValueError(f"Unknown profile: {override_profile}")
        profile = PROFILES[override_profile]
        if gpu is not None and gpu.vram_total_mb > 0:
            profile = replace(profile, vram_budget_mb=gpu.vram_total_mb)
        return _apply_backend_override(profile, gpu, override_backend)

    if gpu is None:
        return _apply_backend_override(PROFILES["vulkan_fallback"], None, override_backend)

    cc = gpu.compute_capability or infer_cc_from_name(gpu.name) or (7, 5)
    vram = gpu.vram_total_mb
    # CUDA 12.4 binaries require R528+ Windows drivers; older drivers fall back cleanly to Vulkan.
    cuda_driver_ok = gpu.driver_major == 0 or gpu.driver_major >= 528

    if not cuda_driver_ok:
        base = replace(
            PROFILES["vulkan_fallback"],
            default_model="qwen3_1.7b" if vram < 5500 else "qwen3_4b",
            vram_budget_mb=vram,
        )
        return _apply_backend_override(base, gpu, override_backend)

    is_pascal = cc < (7, 0)
    is_blackwell = cc >= (10, 0)
    supports_bf16 = cc >= (8, 0)
    dtype = "float32" if is_pascal else ("bfloat16" if supports_bf16 else "float16")
    torch_index = "cu128" if is_blackwell else "cu124"
    torch_packages = TORCH_CU128 if is_blackwell else TORCH_CU124
    llama_backend = "cuda-13.5" if is_blackwell else "cuda-12.4"

    if vram < 5500:
        base = replace(
            PROFILES["low_4gb"],
            torch_index=torch_index,
            torch_packages=torch_packages,
            llama_backend=llama_backend,
            vision_dtype=dtype,
            vram_budget_mb=vram,
        )
    elif is_pascal:
        base = replace(
            PROFILES["gtx_pascal"],
            default_model="qwen2.5_7b" if vram >= 10000 else "qwen3_4b",
            vram_budget_mb=vram,
        )
    elif vram < 7500:
        base = replace(
            PROFILES["mid_6gb"],
            torch_index=torch_index,
            torch_packages=torch_packages,
            llama_backend=llama_backend,
            vision_dtype=dtype,
            vram_budget_mb=vram,
        )
    elif vram < 11000:
        base = replace(
            PROFILES["rtx_8gb"],
            torch_index=torch_index,
            torch_packages=torch_packages,
            llama_backend=llama_backend,
            vision_dtype=dtype,
            vram_budget_mb=vram,
        )
    else:
        base = replace(
            PROFILES["rtx_high"],
            torch_index=torch_index,
            torch_packages=torch_packages,
            llama_backend=llama_backend,
            vision_dtype=dtype,
            vram_budget_mb=vram,
        )
    return _apply_backend_override(base, gpu, override_backend)


def _apply_backend_override(
    profile: HardwareProfile,
    gpu: GpuInfo | None,
    override_backend: str,
) -> HardwareProfile:
    if override_backend == "auto":
        return profile
    if override_backend == "vulkan":
        return replace(
            profile,
            llama_backend="vulkan",
            flash_attn=False,
            kv_cache_type=None,
            vision_device="cuda" if gpu is not None and profile.torch_index != "cpu" else "cpu",
            vision_dtype="float32" if gpu is None or (gpu.compute_capability and gpu.compute_capability < (7, 0)) else profile.vision_dtype,
        )
    if override_backend in ("cuda-12.4", "cuda-13.5"):
        cc = gpu.compute_capability if gpu else None
        is_pascal = cc is not None and cc < (7, 0)
        return replace(
            profile,
            llama_backend=override_backend,
            torch_index="cu128" if override_backend == "cuda-13.5" else "cu124",
            torch_packages=TORCH_CU128 if override_backend == "cuda-13.5" else TORCH_CU124,
            vision_device="cuda",
            flash_attn=False if is_pascal else profile.flash_attn,
            kv_cache_type=None if is_pascal else profile.kv_cache_type,
        )
    raise ValueError(f"Unsupported backend override: {override_backend}")


def resolve_runtime_profile(
    root: Path | None = None,
    *,
    override_profile: str = "auto",
    override_backend: str = "auto",
) -> HardwareProfile:
    """Load saved config.local.json profile or probe hardware dynamically."""
    saved = load_local_config(root)
    if override_profile == "auto" and isinstance(saved.get("profile"), str) and saved["profile"] in PROFILES:
        override_profile = saved["profile"]
    if override_backend == "auto" and isinstance(saved.get("llama_backend"), str):
        override_backend = saved["llama_backend"]
    gpu = probe_nvidia_smi() or probe_torch_gpu()
    profile = select_profile(gpu, override_profile=override_profile, override_backend=override_backend)
    if isinstance(saved.get("default_model"), str):
        profile = replace(profile, default_model=saved["default_model"])
    return profile


def verify_torch_runtime(profile: HardwareProfile) -> dict:
    """Verify PyTorch can execute on the configured device and compute capability."""
    import torch

    result = {
        "torch_version": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": profile.vision_device,
        "vision_dtype": profile.vision_dtype,
    }
    if profile.vision_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU expected by profile, but PyTorch cannot access CUDA. "
                "Re-run setup.ps1 with -Backend vulkan or update your NVIDIA driver."
            )
        cc = torch.cuda.get_device_capability(0)
        arches = torch.cuda.get_arch_list()
        needed = f"sm_{cc[0]}{cc[1]}"
        # Run a tiny kernel test to prove binary kernel compatibility (catches sm_61 on cu128).
        val = int(torch.arange(4, device="cuda").sum().item())
        if val != 6:
            raise RuntimeError("CUDA kernel self-test returned unexpected output.")
        free, total = torch.cuda.mem_get_info(0)
        result.update(
            gpu_name=torch.cuda.get_device_name(0),
            compute_capability=needed,
            supported_arches=arches,
            vram_free_mb=int(free // 2**20),
            vram_total_mb=int(total // 2**20),
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect GPU hardware and choose an Everyweeb profile.")
    parser.add_argument("--profile", default="auto", choices=("auto", *PROFILES.keys()))
    parser.add_argument("--backend", default="auto", choices=("auto", "cuda-12.4", "cuda-13.5", "vulkan"))
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    parser.add_argument("--save", action="store_true", help="Persist detected settings to config.local.json")
    parser.add_argument("--verify", action="store_true", help="Run a PyTorch GPU/CPU kernel self-test")
    parser.add_argument("--root", type=Path, help="Workspace root directory")
    args = parser.parse_args()

    gpu = probe_nvidia_smi() or probe_torch_gpu()
    profile = select_profile(gpu, override_profile=args.profile, override_backend=args.backend)
    payload = {
        "gpu": None if gpu is None else {
            "name": gpu.name,
            "vram_total_mb": gpu.vram_total_mb,
            "vram_used_mb": gpu.vram_used_mb,
            "driver_version": gpu.driver_version,
            "compute_capability": (
                f"{gpu.compute_capability[0]}.{gpu.compute_capability[1]}" if gpu.compute_capability else None
            ),
        },
        "profile": profile.to_dict(),
    }
    if args.verify:
        payload["runtime_check"] = verify_torch_runtime(profile)
    if args.save:
        save_local_config(
            {
                "profile": profile.name,
                "llama_backend": profile.llama_backend,
                "torch_index": profile.torch_index,
                "vision_device": profile.vision_device,
                "vision_dtype": profile.vision_dtype,
                "default_model": profile.default_model,
                "gpu_name": gpu.name if gpu else "CPU / Vulkan",
                "vram_total_mb": gpu.vram_total_mb if gpu else 0,
            },
            root=args.root,
        )
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        gpu_label = f"{gpu.name} ({gpu.vram_total_mb} MB, CC {gpu.compute_capability})" if gpu else "No NVIDIA CUDA GPU"
        print(f"Detected GPU : {gpu_label}")
        print(f"Profile      : {profile.name} — {profile.description}")
        print(f"PyTorch wheel: {profile.torch_index} ({', '.join(profile.torch_packages)})")
        print(f"llama.cpp    : {profile.llama_backend} (flash_attn={profile.flash_attn}, kv={profile.kv_cache_type or 'f16'})")
        print(f"Vision       : device={profile.vision_device}, dtype={profile.vision_dtype}, preload={profile.preload_mode}")
        print(f"Default LLM  : {profile.default_model}")
        if "runtime_check" in payload:
            rc = payload["runtime_check"]
            print(f"Torch check  : OK ({rc['torch_version']}, cuda={rc['torch_cuda']})")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Hardware check failed: {exc}", file=sys.stderr)
        sys.exit(1)
