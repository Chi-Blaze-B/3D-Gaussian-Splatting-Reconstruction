"""
3D 高斯泼溅：核心模块、光栅化器与训练器。
默认使用 NVRTC 逐瓦片光栅化后端（直接调用 PyTorch 自带 NVRTC 编译，无预编译 CUDA 扩展），
不可用或异常时自动回退纯 PyTorch 逐像素实现。球谐函数最高 3 阶。
"""

import os
import gc
import ctypes
import glob
import hashlib
import logging
import math
import re
import sys
import threading
from dataclasses import dataclass, field, replace
from typing import Optional, List, Dict, Union, Callable, Tuple
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# ---------- 训练超参数 ----------
LR_POSITIONS = 1.6e-4
LR_LOG_SCALES = 5.0e-3
LR_OPACITIES = 5.0e-2
LR_ROTATIONS = 1.0e-3
LR_SH = 2.5e-3
LR_FOCAL = 1.0e-5

DENSIFY_EVERY = 100
PRUNE_EVERY = 1000
GRAD_THRESH_BASE = 0.0002
SCALE_THRESH = 0.01
MIN_OPACITY = 0.005
SH_WARMUP_STEPS = 200
SSIM_WARMUP_STEPS = 500
SSIM_WEIGHT_MAX = 0.2
GRAD_CLIP_NORM = 10.0
LOSS_THRESHOLD = 1.0
CHECKPOINT_INTERVAL_STEPS = 500
LR_DECAY_STEPS = 1000
LR_DECAY_GAMMA = 0.998
USE_LR_SCHEDULE = True


# ---------- 硬件探测 ----------

def _detect_gpu_available_memory_gb(device_index: int = 0) -> float:
    """可用显存（GB）。优先 free*0.95，失败退回 total*0.8。"""
    if not torch.cuda.is_available():
        return 0.0
    try:
        free_bytes, _ = torch.cuda.mem_get_info(device_index)
        usable = free_bytes * 0.95 / (1024 ** 3)
        if usable > 0:
            return usable
    except Exception:
        pass
    try:
        total = torch.cuda.get_device_properties(device_index).total_memory
        return total * 0.8 / (1024 ** 3)
    except Exception:
        return 0.0


def _detect_system_memory_gb() -> float:
    """系统内存（GB）。psutil → sysconf → /proc/meminfo → Windows ctypes。"""
    try:
        import psutil  # type: ignore
        return float(psutil.virtual_memory().total) / (1024 ** 3)
    except Exception:
        pass

    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return float(pages * page_size) / (1024 ** 3)
        except (ValueError, OSError, AttributeError):
            pass

    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return float(line.split()[1]) / (1024 ** 2)
    except Exception:
        pass

    if sys.platform == "win32":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_uint32),
                    ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullTotalPhys) / (1024 ** 3)
        except Exception:
            pass

    return 0.0


@dataclass
class RenderConfig:
    """光栅化器与高斯数量上限的硬件相关配置。"""
    raster_chunk: int
    radius_max: int
    max_gaussians: int
    source: str
    hardware_gb: float

    @property
    def max_span(self) -> int:
        return 2 * self.radius_max + 1


def _tune_for_gpu(vram_gb: float) -> RenderConfig:
    """纯 PyTorch 回退路径按可用显存分档（保守；NVRTC 路径见 _tune_for_nvrtc）。"""
    if vram_gb < 4:
        return RenderConfig(2048, 3, 150_000, "cuda", vram_gb)
    if vram_gb < 6:
        return RenderConfig(4096, 3, 250_000, "cuda", vram_gb)
    if vram_gb < 8:
        return RenderConfig(4096, 4, 350_000, "cuda", vram_gb)
    if vram_gb < 12:
        return RenderConfig(4096, 4, 500_000, "cuda", vram_gb)
    if vram_gb < 16:
        return RenderConfig(4096, 4, 700_000, "cuda", vram_gb)
    if vram_gb < 24:
        return RenderConfig(4096, 5, 1_000_000, "cuda", vram_gb)
    return RenderConfig(4096, 5, 1_500_000, "cuda", vram_gb)


def _tune_for_cpu(ram_gb: float) -> RenderConfig:
    """按系统内存分档。max_gaussians 保守是为限制 CPU 渲染时间，而非防内存溢出。"""
    if ram_gb < 8:
        return RenderConfig(32, 3, 50_000, "cpu", ram_gb)
    if ram_gb < 16:
        return RenderConfig(48, 3, 100_000, "cpu", ram_gb)
    if ram_gb < 32:
        return RenderConfig(64, 4, 200_000, "cpu", ram_gb)
    if ram_gb < 64:
        return RenderConfig(96, 4, 300_000, "cpu", ram_gb)
    if ram_gb < 128:
        return RenderConfig(128, 4, 400_000, "cpu", ram_gb)
    return RenderConfig(192, 4, 600_000, "cpu", ram_gb)


# NVRTC 逐瓦片后端显存预算（GTX 1050 Ti 4GB 实测拟合，含 Adam/SSIM/稠密化瞬时）：
# 单步峰值 ≈ 16 MiB + 0.00024 MiB/像素 + 0.00112 MiB/高斯；
# 稠密化瞬时峰值 ≈ 100 MiB + 0.00235 MiB/高斯（按 40% 分裂的最坏情况）。
_NVRTC_RADIUS_MAX = 16
_NVRTC_MIN_GAUSSIANS = 10_000
_NVRTC_MAX_GAUSSIANS = 3_000_000
_NVRTC_REF_WIDTH = 1920
_NVRTC_REF_HEIGHT = 1080
_NVRTC_STEP_BUDGET_FRAC = 0.76
_NVRTC_DENSIFY_BUDGET_FRAC = 0.72
_NVRTC_STEP_FIXED_MIB = 16.0
_NVRTC_STEP_MIB_PER_PIXEL = 0.00024
_NVRTC_STEP_MIB_PER_GAUSS = 0.00112
_NVRTC_DENSIFY_FIXED_MIB = 100.0
_NVRTC_DENSIFY_MIB_PER_GAUSS = 0.00235
_PYTORCH_FALLBACK_RADIUS_MAX = 3


def _resolve_tune_pixels(image_width: Optional[int], image_height: Optional[int]):
    """返回 (像素数, 显示标签, 是否为实际分辨率)。缺省按 1920×1080 参考估算。"""
    w = int(image_width) if image_width is not None else 0
    h = int(image_height) if image_height is not None else 0
    if w > 0 and h > 0:
        return float(w) * float(h), f"{w}x{h}", True
    return (float(_NVRTC_REF_WIDTH * _NVRTC_REF_HEIGHT),
            f"{_NVRTC_REF_WIDTH}x{_NVRTC_REF_HEIGHT}（参考）", False)


def _resolve_tune_device_index(device: Optional[str], device_index: int) -> int:
    """从 device 字符串（如 cuda:1）解析设备序号；未显式指定时用当前 CUDA 设备或 device_index。"""
    if device:
        try:
            d = torch.device(str(device))
        except Exception:
            d = None
        if d is not None and d.type == "cuda" and d.index is not None:
            return int(d.index)
    if device is None or str(device) in ("auto", "cuda"):
        if int(device_index) == 0:
            try:
                return int(torch.cuda.current_device())
            except Exception:
                pass
    return int(device_index)


def _tune_for_nvrtc(vram_gb: float, image_width: Optional[int] = None,
                    image_height: Optional[int] = None):
    """按可用显存与帧分辨率推导 NVRTC 配置，同时受单步与稠密化峰值约束。"""
    pixels, pixels_label, pixels_actual = _resolve_tune_pixels(image_width, image_height)
    usable_mib = float(vram_gb) * 1024.0
    step_budget = usable_mib * _NVRTC_STEP_BUDGET_FRAC
    dens_budget = usable_mib * _NVRTC_DENSIFY_BUDGET_FRAC
    step_fixed = _NVRTC_STEP_FIXED_MIB + _NVRTC_STEP_MIB_PER_PIXEL * pixels
    cap_step = (step_budget - step_fixed) / _NVRTC_STEP_MIB_PER_GAUSS
    cap_dens = (dens_budget - _NVRTC_DENSIFY_FIXED_MIB) / _NVRTC_DENSIFY_MIB_PER_GAUSS
    cap_raw = min(cap_step, cap_dens)
    limiter = "单步" if cap_step <= cap_dens else "稠密化"
    cap = int(cap_raw)
    clamp_note = ""
    if cap < _NVRTC_MIN_GAUSSIANS:
        cap = _NVRTC_MIN_GAUSSIANS
        clamp_note = f"下限 {_NVRTC_MIN_GAUSSIANS}"
    elif cap > _NVRTC_MAX_GAUSSIANS:
        cap = _NVRTC_MAX_GAUSSIANS
        clamp_note = f"上限 {_NVRTC_MAX_GAUSSIANS}"
    legacy = _tune_for_gpu(vram_gb)
    cfg = RenderConfig(
        raster_chunk=legacy.raster_chunk,
        radius_max=_NVRTC_RADIUS_MAX,
        max_gaussians=cap,
        source="cuda-nvrtc",
        hardware_gb=float(vram_gb),
    )
    info = {
        "pixels_label": pixels_label,
        "pixels_actual": pixels_actual,
        "step_fixed_mib": step_fixed,
        "step_budget_mib": step_budget,
        "densify_budget_mib": dens_budget,
        "cap_step": int(cap_step),
        "cap_densify": int(cap_dens),
        "limiter": limiter,
        "clamp_note": clamp_note,
        "raw_cap": int(cap_raw),
    }
    return cfg, info


def auto_tune_config(device: Optional[str] = None,
                     vram_gb: Optional[float] = None,
                     ram_gb: Optional[float] = None,
                     device_index: int = 0,
                     image_width: Optional[int] = None,
                     image_height: Optional[int] = None) -> RenderConfig:
    """按训练设备、可用显存与帧分辨率自动推导渲染配置。"""
    if device is None or device == "auto":
        use_cuda = torch.cuda.is_available()
    else:
        use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()

    if use_cuda:
        dev_idx = _resolve_tune_device_index(device, device_index)
        nvrtc_ok, nvrtc_reason = _tile_nvrtc_preflight(dev_idx)
        if vram_gb is None:
            vram_gb = _detect_gpu_available_memory_gb(dev_idx)
        if nvrtc_ok and vram_gb and vram_gb > 0:
            cfg, info = _tune_for_nvrtc(vram_gb, image_width, image_height)
            logger.info(
                "[AutoTune] 设备=%s 可用显存 %.1fGB 帧 %s → NVRTC: "
                "raster_chunk=%d radius_max=%d max_span=%d max_gaussians=%d "
                "(固定开销约 %.0fMiB，%s约束%s)",
                device or "cuda", cfg.hardware_gb, info["pixels_label"],
                cfg.raster_chunk, cfg.radius_max, cfg.max_span, cfg.max_gaussians,
                info["step_fixed_mib"], info["limiter"],
                f"，按{info['clamp_note']}钳制" if info["clamp_note"] else "",
            )
            if not info["pixels_actual"]:
                logger.info("[AutoTune] 未指定帧分辨率，按 %s 估算；训练时将按实际帧尺寸重算。",
                            info["pixels_label"])
            if info["raw_cap"] < _NVRTC_MIN_GAUSSIANS:
                logger.warning(
                    "[AutoTune] 帧 %s 固定显存开销约 %.0fMiB 已接近/超过预算，"
                    "高斯上限取最小值 %d；建议降低 --scale 或减小分辨率。",
                    info["pixels_label"], info["step_fixed_mib"], _NVRTC_MIN_GAUSSIANS,
                )
            return cfg
        if vram_gb and vram_gb > 0:
            cfg = _tune_for_gpu(vram_gb)
            logger.info(
                "[AutoTune] 设备=%s 可用显存 %.1fGB → PyTorch 回退档位%s: "
                "raster_chunk=%d radius_max=%d max_span=%d max_gaussians=%d",
                device or "cuda", cfg.hardware_gb,
                f"（NVRTC 不可用：{nvrtc_reason}）" if nvrtc_reason else "",
                cfg.raster_chunk, cfg.radius_max, cfg.max_span, cfg.max_gaussians,
            )
            return cfg
        logger.warning("[AutoTune] 指定 CUDA 但探测不到显存，回落为 fallback。")
        cfg = RenderConfig(32, 3, 50_000, "fallback", 0.0)
        logger.warning(
            "[AutoTune] fallback → raster_chunk=%d radius_max=%d "
            "max_span=%d max_gaussians=%d",
            cfg.raster_chunk, cfg.radius_max, cfg.max_span, cfg.max_gaussians,
        )
        return cfg

    if ram_gb is None:
        ram_gb = _detect_system_memory_gb()
    if ram_gb and ram_gb > 0:
        cfg = _tune_for_cpu(ram_gb)
        logger.info(
            "[AutoTune] 设备=%s 系统内存 %.1fGB → "
            "raster_chunk=%d radius_max=%d max_span=%d max_gaussians=%d",
            device or "cpu", cfg.hardware_gb,
            cfg.raster_chunk, cfg.radius_max, cfg.max_span, cfg.max_gaussians,
        )
        return cfg

    cfg = RenderConfig(32, 3, 50_000, "fallback", 0.0)
    logger.warning(
        "[AutoTune] 无法探测系统内存，使用保守默认 → "
        "raster_chunk=%d radius_max=%d max_span=%d max_gaussians=%d",
        cfg.raster_chunk, cfg.radius_max, cfg.max_span, cfg.max_gaussians,
    )
    return cfg


# ---------- 帧加载 ----------
def _load_frame_from_path(path: str) -> np.ndarray:
    import cv2
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read frame: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def _load_frame_raw(path: str) -> np.ndarray:
    """读为 uint8 RGB，占用内存为 float32 的 1/4。"""
    import cv2
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read frame: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class LazyFrames:
    """帧容器：预载 uint8，按需转 float32。

    LRU 缓存同样以 uint8 存储，避免调用方按 uint8 估算内存、
    实际缓存 float32 造成 4 倍超支。
    """

    def __init__(self, sources: List[Union[str, np.ndarray]], preload: bool = True,
                 cache_size: int = 0):
        self._sources = sources
        self._cache_size = max(0, cache_size)
        self._cache: OrderedDict = OrderedDict()  # src -> uint8 ndarray
        self._raw: Optional[List[Optional[np.ndarray]]] = None
        self._hits = 0
        self._misses = 0
        if preload:
            raw_list: List[Optional[np.ndarray]] = [None] * len(sources)
            for i, src in enumerate(sources):
                raw_list[i] = _load_frame_raw(src) if isinstance(src, str) else src
            self._raw = raw_list

    def __len__(self):
        return len(self._sources)

    def __iter__(self):
        for idx in range(len(self._sources)):
            yield self.__getitem__(idx)

    def __getitem__(self, idx):
        n = len(self._sources)
        if isinstance(idx, slice):
            return [self.__getitem__(i) for i in range(*idx.indices(n))]
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(f"Frame index {idx} out of range [0, {n-1}]")
        src = self._sources[idx]
        if not isinstance(src, str):
            return src

        if self._cache_size > 0:
            cached = self._cache.get(src)
            if cached is not None:
                self._hits += 1
                self._cache.move_to_end(src)
                return cached.astype(np.float32) / 255.0
            self._misses += 1
            raw = self._load_raw(src, idx)
            self._cache[src] = raw
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return raw.astype(np.float32) / 255.0

        return self._convert(src, idx)

    def _load_raw(self, src: str, idx: int) -> np.ndarray:
        """优先从预载 _raw 取 uint8；缺失时读盘。"""
        if self._raw is not None:
            raw = self._raw[idx]
            if raw is not None:
                return raw
        return _load_frame_raw(src)

    def _convert(self, src: str, idx: int) -> np.ndarray:
        raw_frame = self._raw[idx] if self._raw is not None else None
        if raw_frame is not None:
            return raw_frame.astype(np.float32) / 255.0
        return _load_frame_from_path(src)

    def preload(self) -> None:
        if self._raw is None:
            self._raw = [None] * len(self._sources)
        for i, src in enumerate(self._sources):
            if isinstance(src, str) and self._raw[i] is None:
                self._raw[i] = _load_frame_raw(src)
            elif not isinstance(src, str):
                self._raw[i] = src

    def clear_cache(self) -> None:
        self._cache.clear()

    def cache_stats(self) -> Dict[str, int]:
        return {"hits": self._hits, "misses": self._misses}

    @property
    def preloaded(self) -> bool:
        return self._raw is not None


# ---------- 四元数工具 ----------
def quat_to_rot(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q, dim=-1, p=2)
    w, x, y, z = q.unbind(dim=-1)
    R = torch.zeros((*q.shape[:-1], 3, 3), dtype=q.dtype, device=q.device)
    R[..., 0, 0] = 1 - 2 * (y ** 2 + z ** 2)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x ** 2 + z ** 2)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x ** 2 + y ** 2)
    return R


def build_covariance(log_scales: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
    s = torch.exp(log_scales)
    R = quat_to_rot(rotations)
    # Σ = R diag(s)² Rᵀ，等价于把尺度缩放到 R 的列上
    M = R * s.unsqueeze(1)
    return M @ M.transpose(1, 2)


# ---------- 球谐求值 ----------
def eval_sh(deg: int, sh_coeffs: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """对方向 dirs 求值球谐，返回 [N, 3] 颜色。"""
    dirs = F.normalize(dirs, dim=-1)
    if deg == 0:
        return torch.clamp(sh_coeffs[:, 0] * 0.28209479177387814 + 0.5, 0.0, 1.0)

    N = sh_coeffs.shape[0]
    device = sh_coeffs.device
    dtype = sh_coeffs.dtype
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]

    sh0 = torch.ones(N, 1, device=device, dtype=dtype) * 0.28209479177387814
    sh1 = torch.stack([
        0.4886025119029199 * y,
        0.4886025119029199 * z,
        0.4886025119029199 * x
    ], dim=1)
    sh2 = torch.stack([
        1.0925484305920792 * x * y,
        1.0925484305920792 * y * z,
        0.9461746957575601 * z * z - 0.31539156525252005,
        1.0925484305920792 * x * z,
        0.5462742152960396 * (x * x - y * y)
    ], dim=1)
    sh3 = torch.stack([
        0.5900435899266435 * y * (3 * x * x - y * y),
        2.890611442640554 * x * y * z,
        0.4570457994644658 * y * (5 * z * z - 1),
        0.3731763325901154 * z * (5 * z * z - 3),
        0.4570457994644658 * x * (5 * z * z - 1),
        1.445305721320277 * z * (x * x - y * y),
        0.5900435899266435 * x * (x * x - 3 * y * y)
    ], dim=1)

    basis = torch.cat([sh0, sh1, sh2, sh3][:deg + 1], dim=1)
    color = torch.einsum('nc, ncd -> nd', basis, sh_coeffs[:, :basis.shape[1], :])
    return torch.clamp(color + 0.5, 0.0, 1.0)


# ---------- 高斯表示 ----------
@dataclass
class Gaussian3D:
    positions: torch.Tensor = field(default_factory=lambda: torch.empty(0, 3))
    log_scales: torch.Tensor = field(default_factory=lambda: torch.empty(0, 3))
    opacities_raw: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    rotations: torch.Tensor = field(default_factory=lambda: torch.empty(0, 4))
    sh_coeffs: torch.Tensor = field(default_factory=lambda: torch.empty(0, 16, 3))

    @property
    def num_gaussians(self) -> int:
        return self.positions.shape[0]

    @property
    def opacities(self) -> torch.Tensor:
        return torch.sigmoid(self.opacities_raw)

    @property
    def cov3d(self) -> torch.Tensor:
        return build_covariance(self.log_scales, self.rotations)

    def export_ply_dict(self) -> Dict[str, np.ndarray]:
        return {
            "positions": self.positions.detach().cpu().numpy(),
            "scales": self.log_scales.detach().cpu().numpy(),
            "opacities": self.opacities_raw.detach().cpu().numpy(),
            "rotations": self.rotations.detach().cpu().numpy(),
            "sh_coeffs": self.sh_coeffs.detach().cpu().numpy(),
        }

    def initialize_from_dict(self, data: Dict[str, np.ndarray], device: str = "cpu") -> "Gaussian3D":
        device = torch.device(device)
        self.positions = torch.from_numpy(data["positions"]).float().to(device).clone()
        scales_np = data["scales"]
        if scales_np.ndim == 1 or scales_np.shape[1] == 1:
            scales_3 = np.repeat(scales_np, 3, axis=1) if scales_np.ndim == 2 else np.stack([scales_np] * 3, axis=1)
            scales_3 = scales_3 * (1.0 + 0.01 * np.random.randn(*scales_3.shape))
        else:
            scales_3 = scales_np
        self.log_scales = torch.from_numpy(np.log(np.maximum(scales_3, 1e-6))).float().to(device).clone()
        ops_np = np.clip(data.get("opacities", np.zeros(self.positions.shape[0])), 1e-6, 1.0 - 1e-6)
        self.opacities_raw = torch.logit(torch.from_numpy(ops_np)).float().to(device).clone()
        self.rotations = torch.from_numpy(data["rotations"]).float().to(device).clone()
        sh_in = torch.from_numpy(data["sh_coeffs"]).float().to(device)
        if sh_in.shape[1] < 16:
            pad = torch.zeros(sh_in.shape[0], 16 - sh_in.shape[1], 3, device=device)
            sh_in = torch.cat([sh_in, pad], dim=1)
        self.sh_coeffs = sh_in.clone()
        for t in [self.positions, self.log_scales, self.opacities_raw,
                  self.rotations, self.sh_coeffs]:
            t.requires_grad_(True)
        return self


def densify_initial_gaussians(gaussians: Gaussian3D, expansion_factor: int = 8, noise_scale: float = 0.02):
    """对初始稀疏高斯做复制加噪（全向量化）。"""
    n = gaussians.num_gaussians
    if n == 0:
        return
    device = gaussians.positions.device
    dtype = gaussians.positions.dtype
    S = gaussians.sh_coeffs.shape[1]

    idx = torch.arange(n, device=device).repeat_interleave(expansion_factor)
    m = n * expansion_factor

    new_pos = gaussians.positions.detach()[idx] + \
        torch.randn(m, 3, device=device, dtype=dtype) * noise_scale
    new_log_scales = gaussians.log_scales.detach()[idx] + math.log(0.8)
    new_opa = gaussians.opacities_raw.detach()[idx] + \
        torch.randn(m, device=device, dtype=dtype) * 0.1
    new_rot = gaussians.rotations.detach()[idx] + \
        torch.randn(m, 4, device=device, dtype=dtype) * 0.01
    new_sh = gaussians.sh_coeffs.detach()[idx] + \
        torch.randn(m, S, 3, device=device, dtype=dtype) * 0.01

    gaussians.positions = new_pos.requires_grad_(True)
    gaussians.log_scales = new_log_scales.requires_grad_(True)
    gaussians.opacities_raw = new_opa.requires_grad_(True)
    gaussians.rotations = new_rot.requires_grad_(True)
    gaussians.sh_coeffs = new_sh.requires_grad_(True)


# ---------- NVRTC 逐瓦片光栅化后端 ----------
#
# 直接 ctypes 调用 PyTorch 自带的 NVRTC 把 `gs_tile_raster.cu` 中的完整 CUDA 源编译为单个 CUBIN，
# 再通过 CUDA Driver API (cuModuleLoadData + cuLaunchKernel) 加载/启动。
# 前向：preprocess -> tile_fill -> argsort -> render_fwd
# 反向：render_bwd -> preprocess_bwd
# 纯 PyTorch 逐像素实现保留为 _forward_pytorch 回退路径。

_TILE_SIZE = 16
_TILE_BATCH = 256
_TILE_KERNEL_NAMES = (
    "gs_tile_preprocess",
    "gs_tile_fill",
    "gs_tile_render_fwd",
    "gs_tile_render_bwd",
    "gs_tile_preprocess_bwd",
)

_TILE_CUDA_SRC_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "gs_tile_raster.cu")


def _load_tile_cuda_src() -> str:
    try:
        with open(_TILE_CUDA_SRC_PATH, "r", encoding="utf-8") as f:
            return f.read().replace("\r\n", "\n")
    except OSError as exc:
        raise RuntimeError(
            f"无法读取 NVRTC kernel 源文件: {_TILE_CUDA_SRC_PATH}: {exc}") from exc


_TILE_CUDA_SRC = _load_tile_cuda_src()
_TILE_SOURCE_SHA256 = hashlib.sha256(_TILE_CUDA_SRC.encode("utf-8")).hexdigest()

# ---------- NVRTC 运行时、缓存与驱动封装 ----------

_TILE_BACKEND_LOCK = threading.RLock()
_TILE_RUNTIME: Optional["_TileRuntime"] = None
_TILE_MODULES: Dict[Tuple, "_TileModule"] = {}
_TILE_CTX_ANCHORS: Dict[int, torch.Tensor] = {}
_TILE_PRIMARY_CTX: Dict[int, int] = {}
_TILE_PREFLIGHT_CACHE: Dict[Tuple[int, str], Tuple[bool, str]] = {}


def _tile_get_runtime() -> "_TileRuntime":
    global _TILE_RUNTIME
    if _TILE_RUNTIME is None:
        _TILE_RUNTIME = _TileRuntime()
    return _TILE_RUNTIME


def _tile_nvrtc_preflight(device_index: int = 0) -> Tuple[bool, str]:
    """预检 NVRTC 逐瓦片后端能否用于当前设备（不编译 CUBIN）。返回 (可用, 原因)。"""
    raw = os.environ.get("GAUSSIAN_RASTER_BACKEND", "auto")
    mode = str(raw).strip().lower() or "auto"
    if mode == "pytorch":
        return False, "GAUSSIAN_RASTER_BACKEND=pytorch"
    if not torch.cuda.is_available():
        return False, "CUDA 不可用"
    key = (int(device_index), mode)
    cached = _TILE_PREFLIGHT_CACHE.get(key)
    if cached is not None:
        return cached
    ok = False
    reason = ""
    try:
        with _TILE_BACKEND_LOCK:
            rt = _tile_get_runtime()
        major, minor = torch.cuda.get_device_capability(int(device_index))
        sm_int = int(major) * 10 + int(minor)
        if sm_int in rt.nvrtc.supported_archs:
            ok = True
        else:
            reason = f"sm_{sm_int} 不在 NVRTC 支持列表 {rt.nvrtc.supported_archs}"
    except Exception as exc:
        reason = str(exc) or type(exc).__name__
    result = (ok, reason)
    _TILE_PREFLIGHT_CACHE[key] = result
    return result


class _TileNvrtcError(RuntimeError):
    pass


class _TileDriverError(RuntimeError):
    pass


def _tile_gpu_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]", "_", str(name or ""))
    return slug or "GPU"


def _tile_cache_root() -> str:
    env_root = os.environ.get("GAUSSIAN_NVRTC_CACHE_DIR")
    if env_root:
        return os.path.abspath(os.path.expanduser(env_root))
    # 默认缓存根为项目目录（gaussian.py 所在目录），实际 CUBIN 写入其下 gs_tile_raster/。
    return os.path.dirname(os.path.abspath(__file__))


def _tile_cache_dir() -> str:
    return os.path.join(_tile_cache_root(), "gs_tile_raster")


def _tile_load_nvrtc_lib():
    errors: List[str] = []
    major = 12
    if torch.version.cuda:
        try:
            major = int(str(torch.version.cuda).split(".")[0])
        except Exception:
            pass
    torch_lib = os.path.join(os.path.dirname(os.path.abspath(torch.__file__)), "lib")
    candidates: List[str] = []

    if sys.platform == "win32":
        primary = os.path.join(torch_lib, f"nvrtc64_{major}0_0.dll")
        if os.path.exists(primary):
            try:
                return ctypes.CDLL(primary)
            except OSError as exc:
                errors.append(f"{primary}: {exc}")
        try:
            from torch.cuda._utils import _get_nvrtc_library  # type: ignore
            return _get_nvrtc_library()
        except Exception as exc:
            errors.append(f"torch._get_nvrtc_library: {exc}")
        candidates += sorted(glob.glob(os.path.join(torch_lib, "nvrtc64_*_0.dll")))
        for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
            if root:
                candidates.append(os.path.join(root, "bin", f"nvrtc64_{major}0_0.dll"))
                candidates += sorted(glob.glob(os.path.join(root, "bin", "nvrtc64_*_0.dll")))
        candidates += [f"nvrtc64_{major}0_0.dll", "nvrtc64_120_0.dll"]
    elif sys.platform.startswith("linux"):
        primary = os.path.join(torch_lib, f"libnvrtc.so.{major}")
        if os.path.exists(primary):
            try:
                return ctypes.CDLL(primary)
            except OSError as exc:
                errors.append(f"{primary}: {exc}")
        try:
            from torch.cuda._utils import _get_nvrtc_library  # type: ignore
            return _get_nvrtc_library()
        except Exception as exc:
            errors.append(f"torch._get_nvrtc_library: {exc}")
        candidates += sorted(glob.glob(os.path.join(torch_lib, "libnvrtc*.so*")))
        for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
            if root:
                for sub in ("lib64", "lib", "targets/x86_64-linux/lib"):
                    d = os.path.join(root, sub)
                    candidates.append(os.path.join(d, f"libnvrtc.so.{major}"))
                    candidates.append(os.path.join(d, "libnvrtc.so"))
        candidates += [f"libnvrtc.so.{major}", "libnvrtc.so"]

    seen = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if os.path.isabs(cand) and not os.path.exists(cand):
            continue
        try:
            return ctypes.CDLL(cand)
        except OSError as exc:
            errors.append(f"{cand}: {exc}")
    raise RuntimeError("无法加载 NVRTC 库: " + "; ".join(errors))


def _tile_load_driver_lib():
    if sys.platform == "win32":
        names = ["nvcuda.dll"]
    elif sys.platform.startswith("linux"):
        names = ["libcuda.so.1", "libcuda.so"]
    else:
        raise RuntimeError(f"CUDA Driver API 不支持当前平台: {sys.platform}")
    errors: List[str] = []
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError as exc:
            errors.append(f"{name}: {exc}")
    raise RuntimeError("无法加载 CUDA 驱动库: " + "; ".join(errors))


class _TileNvrtc:
    def __init__(self, lib):
        self.lib = lib
        self._bind()
        self.version = self._query_version()
        self.supported_archs = self._query_supported_archs()

    def _bind(self) -> None:
        d = self.lib
        u = ctypes.c_void_p
        c_int_p = ctypes.POINTER(ctypes.c_int)
        sz_p = ctypes.POINTER(ctypes.c_size_t)
        c_char_p = ctypes.c_char_p
        c_char_pp = ctypes.POINTER(ctypes.c_char_p)

        def bind(name, argtypes, restype=ctypes.c_int):
            fn = getattr(d, name)
            fn.argtypes = argtypes
            fn.restype = restype
            return fn

        bind("nvrtcVersion", [c_int_p, c_int_p])
        bind("nvrtcGetErrorString", [ctypes.c_int], c_char_p)
        bind("nvrtcCreateProgram", [ctypes.POINTER(u), c_char_p, c_char_p,
                                    ctypes.c_int, c_char_pp, c_char_pp])
        bind("nvrtcDestroyProgram", [ctypes.POINTER(u)])
        bind("nvrtcCompileProgram", [u, ctypes.c_int, c_char_pp])
        bind("nvrtcGetProgramLogSize", [u, sz_p])
        bind("nvrtcGetProgramLog", [u, u])
        bind("nvrtcGetCUBINSize", [u, sz_p])
        bind("nvrtcGetCUBIN", [u, u])
        bind("nvrtcGetNumSupportedArchs", [c_int_p])
        bind("nvrtcGetSupportedArchs", [c_int_p])

    def _result_name(self, code: int) -> str:
        try:
            raw = self.lib.nvrtcGetErrorString(int(code))
            if raw:
                return raw.decode("utf-8", errors="replace")
        except Exception:
            pass
        return f"NVRTC_RESULT_{code}"

    def _query_version(self) -> Tuple[int, int]:
        maj, mn = ctypes.c_int(0), ctypes.c_int(0)
        rc = self.lib.nvrtcVersion(ctypes.byref(maj), ctypes.byref(mn))
        if rc != 0:
            raise _TileNvrtcError(f"nvrtcVersion 失败: {self._result_name(rc)} ({rc})")
        return int(maj.value), int(mn.value)

    def _query_supported_archs(self) -> List[int]:
        n = ctypes.c_int(0)
        rc = self.lib.nvrtcGetNumSupportedArchs(ctypes.byref(n))
        if rc != 0 or n.value <= 0:
            return []
        arr = (ctypes.c_int * n.value)()
        rc = self.lib.nvrtcGetSupportedArchs(arr)
        if rc != 0:
            return []
        return [int(x) for x in arr]

    def _get_log(self, prog) -> str:
        size = ctypes.c_size_t(0)
        rc = self.lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        if rc != 0 or size.value == 0:
            return ""
        buf = ctypes.create_string_buffer(size.value)
        rc = self.lib.nvrtcGetProgramLog(prog, ctypes.cast(buf, ctypes.c_void_p))
        if rc != 0:
            return ""
        return buf.raw.rstrip(b"\x00").decode("utf-8", errors="replace")

    def compile_cubin(self, source: str, cc: int) -> bytes:
        src_b = source.encode("utf-8")
        prog = ctypes.c_void_p()
        rc = self.lib.nvrtcCreateProgram(
            ctypes.byref(prog), src_b, b"gs_tile_raster.cu", 0, None, None)
        if rc != 0:
            raise _TileNvrtcError(
                f"nvrtcCreateProgram 失败: {self._result_name(rc)} ({rc})")
        try:
            opts = [f"--gpu-architecture=sm_{int(cc)}", "--std=c++17"]
            opt_bytes = [o.encode("utf-8") for o in opts]
            opt_arr = (ctypes.c_char_p * len(opt_bytes))(*opt_bytes)
            rc = self.lib.nvrtcCompileProgram(prog, len(opt_bytes), opt_arr)
            log = self._get_log(prog)
            if rc != 0:
                msg = f"nvrtcCompileProgram 失败: {self._result_name(rc)} ({rc})"
                if log.strip():
                    msg += "\n--- NVRTC log ---\n" + log.rstrip()
                raise _TileNvrtcError(msg)

            size = ctypes.c_size_t(0)
            rc = self.lib.nvrtcGetCUBINSize(prog, ctypes.byref(size))
            if rc != 0:
                raise _TileNvrtcError(
                    f"nvrtcGetCUBINSize 失败: {self._result_name(rc)} ({rc})")
            if size.value == 0:
                raise _TileNvrtcError("nvrtcGetCUBIN 返回空 CUBIN")
            buf = ctypes.create_string_buffer(size.value)
            rc = self.lib.nvrtcGetCUBIN(prog, ctypes.cast(buf, ctypes.c_void_p))
            if rc != 0:
                raise _TileNvrtcError(
                    f"nvrtcGetCUBIN 失败: {self._result_name(rc)} ({rc})")
            return buf.raw[:size.value]
        finally:
            if prog.value:
                try:
                    self.lib.nvrtcDestroyProgram(ctypes.byref(prog))
                except Exception:
                    pass


class _TileDriver:
    def __init__(self, lib):
        self.lib = lib
        self._bind()
        self.version = self._query_version()

    def _bind(self) -> None:
        d = self.lib
        c_int = ctypes.c_int
        c_int_p = ctypes.POINTER(c_int)
        c_void_p = ctypes.c_void_p
        c_void_pp = ctypes.POINTER(c_void_p)
        c_char_p = ctypes.c_char_p

        def bind(name, argtypes, restype=c_int):
            fn = getattr(d, name)
            fn.argtypes = argtypes
            fn.restype = restype
            return fn

        bind("cuDriverGetVersion", [c_int_p])
        bind("cuGetErrorName", [c_int, ctypes.POINTER(c_char_p)])
        bind("cuGetErrorString", [c_int, ctypes.POINTER(c_char_p)])
        bind("cuCtxGetCurrent", [c_void_pp])
        bind("cuCtxGetDevice", [c_int_p])
        bind("cuDevicePrimaryCtxRetain", [c_void_pp, c_int])
        bind("cuCtxSetCurrent", [c_void_p])
        bind("cuModuleLoadData", [c_void_pp, c_void_p])
        bind("cuModuleGetFunction", [c_void_pp, c_void_p, c_char_p])
        bind("cuModuleUnload", [c_void_p])
        bind("cuLaunchKernel", [
            c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            c_void_p, c_void_pp, c_void_pp,
        ])

    def _query_version(self) -> int:
        v = ctypes.c_int(0)
        try:
            rc = self.lib.cuDriverGetVersion(ctypes.byref(v))
            if rc == 0:
                return int(v.value)
        except Exception:
            pass
        return -1

    @property
    def driver_version_str(self) -> str:
        v = self.version
        if v < 0:
            return "unknown"
        return f"{v // 1000}.{(v % 1000) // 10}"

    def error_info(self, code: int) -> Tuple[str, str]:
        name, desc = "UNKNOWN", ""
        try:
            p = ctypes.c_char_p()
            if self.lib.cuGetErrorName(int(code), ctypes.byref(p)) == 0 and p.value:
                name = p.value.decode("utf-8", errors="replace")
        except Exception:
            pass
        try:
            p = ctypes.c_char_p()
            if self.lib.cuGetErrorString(int(code), ctypes.byref(p)) == 0 and p.value:
                desc = p.value.decode("utf-8", errors="replace")
        except Exception:
            pass
        return name, desc

    def raise_error(self, code: int, operation: str):
        name, desc = self.error_info(int(code))
        msg = f"CUDA驱动 {operation} 失败: {name} ({code})"
        if desc:
            msg += f" - {desc}"
        raise _TileDriverError(msg)

    def load_module(self, cubin: bytes):
        buf = ctypes.create_string_buffer(cubin, len(cubin))
        module = ctypes.c_void_p()
        rc = self.lib.cuModuleLoadData(
            ctypes.byref(module), ctypes.cast(buf, ctypes.c_void_p))
        if rc != 0:
            self.raise_error(rc, "cuModuleLoadData")
        return module, buf

    def unload_module(self, module) -> None:
        try:
            self.lib.cuModuleUnload(module)
        except Exception:
            pass

    def get_function(self, module, name: str) -> int:
        fn = ctypes.c_void_p()
        rc = self.lib.cuModuleGetFunction(
            ctypes.byref(fn), module, name.encode("utf-8"))
        if rc != 0:
            self.raise_error(rc, f"cuModuleGetFunction({name})")
        return int(fn.value or 0)

    @staticmethod
    def _dims(value) -> Tuple[int, int, int]:
        if isinstance(value, int):
            return int(value), 1, 1
        vals = tuple(int(v) for v in value)
        if len(vals) == 1:
            vals = (vals[0], 1, 1)
        elif len(vals) == 2:
            vals = (vals[0], vals[1], 1)
        elif len(vals) != 3:
            raise ValueError(f"非法 grid/block 维度: {value!r}")
        return vals

    def launch(self, func: int, grid, block, args, stream: int) -> None:
        gx, gy, gz = self._dims(grid)
        bx, by, bz = self._dims(block)
        keep = []
        ptrs = (ctypes.c_void_p * len(args))()
        for idx, arg in enumerate(args):
            if isinstance(arg, torch.Tensor):
                if not arg.is_cuda:
                    raise ValueError("kernel 指针参数必须是 CUDA tensor")
                obj = ctypes.c_void_p(arg.data_ptr())
            elif arg is None:
                obj = ctypes.c_void_p(0)
            elif isinstance(arg, (ctypes.c_int32, ctypes.c_int64, ctypes.c_uint32,
                                  ctypes.c_uint64, ctypes.c_float, ctypes.c_double,
                                  ctypes.c_void_p)):
                obj = arg
            elif isinstance(arg, bool):
                obj = ctypes.c_int32(1 if arg else 0)
            elif isinstance(arg, int):
                if -(2 ** 31) <= arg < 2 ** 31:
                    obj = ctypes.c_int32(arg)
                else:
                    obj = ctypes.c_int64(arg)
            elif isinstance(arg, float):
                obj = ctypes.c_float(arg)
            else:
                raise TypeError(f"不支持的 kernel 参数类型: {type(arg)!r}")
            keep.append(obj)
            ptrs[idx] = ctypes.cast(ctypes.pointer(obj), ctypes.c_void_p)
        hstream = ctypes.c_void_p(int(stream)) if stream else None
        rc = self.lib.cuLaunchKernel(
            ctypes.c_void_p(int(func)), gx, gy, gz, bx, by, bz, 0,
            hstream, ptrs, None)
        if rc != 0:
            self.raise_error(rc, "cuLaunchKernel")


class _TileRuntime:
    def __init__(self):
        self.nvrtc = _TileNvrtc(_tile_load_nvrtc_lib())
        self.driver = _TileDriver(_tile_load_driver_lib())
        if self.driver.version < 0:
            raise RuntimeError("无法通过 cuDriverGetVersion 获取 CUDA 驱动版本")
        cuda_ver = torch.version.cuda
        if not cuda_ver:
            raise RuntimeError("当前 PyTorch 没有 CUDA 版本信息")
        try:
            expected_major = int(str(cuda_ver).split(".")[0])
        except Exception:
            expected_major = None
        if expected_major is not None and self.nvrtc.version[0] != expected_major:
            raise RuntimeError(
                f"NVRTC 主版本 {self.nvrtc.version[0]} 与 torch CUDA {cuda_ver} 不一致")


class _TileModule:
    __slots__ = ("driver", "module", "functions", "image_buffer", "cache_path")

    def __init__(self, driver: _TileDriver, module, functions: Dict[str, int],
                 image_buffer, cache_path: str):
        self.driver = driver
        self.module = module
        self.functions = functions
        self.image_buffer = image_buffer
        self.cache_path = cache_path

    def launch(self, name: str, grid, block, args, stream: int) -> None:
        self.driver.launch(self.functions[name], grid, block, args, stream)


def _tile_enter_device(device_index: int) -> int:
    try:
        prev = int(torch.cuda.current_device())
    except Exception:
        prev = int(device_index)
    if prev != int(device_index):
        torch.cuda.set_device(int(device_index))
    return prev


def _tile_exit_device(prev: int, device_index: int) -> None:
    if int(prev) != int(device_index):
        try:
            torch.cuda.set_device(int(prev))
        except Exception:
            pass


def _tile_ensure_context(driver: _TileDriver, device_index: int) -> None:
    def _ctx_matches() -> bool:
        ctx = ctypes.c_void_p()
        rc = driver.lib.cuCtxGetCurrent(ctypes.byref(ctx))
        if rc != 0 or not ctx.value:
            return False
        cur_dev = ctypes.c_int(-1)
        rc = driver.lib.cuCtxGetDevice(ctypes.byref(cur_dev))
        return rc == 0 and int(cur_dev.value) == int(device_index)

    if _ctx_matches():
        return
    if int(torch.cuda.current_device()) != int(device_index):
        torch.cuda.set_device(int(device_index))
    key = int(device_index)
    # 在当前线程分配一个锚点 tensor，让 PyTorch 把该设备的主上下文绑定为当前上下文。
    _TILE_CTX_ANCHORS[key] = torch.empty(1, device=torch.device("cuda", key))
    if _ctx_matches():
        return
    # 缓存分配器命中时 torch.empty 可能不触发 CUDA runtime 调用，当前线程仍无上下文
    # （典型场景：autograd 反向工作线程首次进入本函数）。显式取出 PyTorch 使用的主
    # 上下文并绑定到当前线程，避免依赖分配器是否恰好触发 runtime 初始化。
    ctx_val = _TILE_PRIMARY_CTX.get(key)
    if not ctx_val:
        ctx = ctypes.c_void_p()
        rc = driver.lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), ctypes.c_int(key))
        if rc != 0:
            driver.raise_error(rc, "cuDevicePrimaryCtxRetain")
        if not ctx.value:
            raise RuntimeError(f"无法获取设备 {key} 的主 CUDA 上下文")
        ctx_val = int(ctx.value)
        _TILE_PRIMARY_CTX[key] = ctx_val
    rc = driver.lib.cuCtxSetCurrent(ctypes.c_void_p(ctx_val))
    if rc != 0:
        driver.raise_error(rc, "cuCtxSetCurrent")
    if not _ctx_matches():
        raise RuntimeError(f"当前线程未能绑定到设备 {device_index} 的 CUDA 上下文")


def _tile_load_module_bytes(driver: _TileDriver, cubin: bytes,
                            names: Tuple[str, ...]):
    module, buf = driver.load_module(cubin)
    funcs: Dict[str, int] = {}
    try:
        for name in names:
            funcs[name] = driver.get_function(module, name)
    except Exception:
        driver.unload_module(module)
        raise
    return module, funcs, buf


def _tile_get_module(device_index: int) -> _TileModule:
    with _TILE_BACKEND_LOCK:
        rt = _tile_get_runtime()
        drv = rt.driver

        prev_dev = None
        changed_dev = False
        try:
            prev_dev = int(torch.cuda.current_device())
        except Exception:
            prev_dev = int(device_index)
        if prev_dev != int(device_index):
            torch.cuda.set_device(int(device_index))
            changed_dev = True
        try:
            _tile_ensure_context(drv, device_index)

            cap_major, cap_minor = torch.cuda.get_device_capability(int(device_index))
            sm_int = int(cap_major) * 10 + int(cap_minor)
            if sm_int not in rt.nvrtc.supported_archs:
                raise RuntimeError(
                    f"当前 GPU 架构 sm_{sm_int} 不在 NVRTC 支持列表 "
                    f"{rt.nvrtc.supported_archs} 中")

            cuda_ver = str(torch.version.cuda)
            drv_ver = drv.driver_version_str
            if drv_ver == "unknown":
                raise RuntimeError("无法获取 CUDA 驱动版本")
            gpu_name = torch.cuda.get_device_name(int(device_index))
            gpu_slug = _tile_gpu_slug(gpu_name)
            sm_name = f"sm{sm_int}"
            source_hash = _TILE_SOURCE_SHA256
            key = (int(device_index), gpu_slug, sm_name, drv_ver, cuda_ver, source_hash)
            cached = _TILE_MODULES.get(key)
            if cached is not None:
                return cached

            cache_dir = _tile_cache_dir()
            fname = f"{gpu_slug}_{sm_name}_drv{drv_ver}_cu{cuda_ver}_{source_hash}.cubin"
            cache_path = os.path.join(cache_dir, fname)
            loaded = None
            if os.path.isfile(cache_path):
                try:
                    with open(cache_path, "rb") as fh:
                        cubin = fh.read()
                    if len(cubin) < 4 or not cubin.startswith(b"\x7fELF"):
                        raise ValueError("不是有效的 CUBIN/ELF 文件")
                    loaded = _tile_load_module_bytes(drv, cubin, _TILE_KERNEL_NAMES)
                except Exception as exc:
                    logger.warning(
                        "NVRTC 磁盘缓存文件无效，将重新编译: %s (%s)", cache_path, exc)
                    try:
                        os.remove(cache_path)
                    except OSError:
                        pass
                    loaded = None

            if loaded is None:
                logger.info("NVRTC 逐瓦片 kernel 首次编译（%s，约需数秒）...", sm_name)
                cubin = rt.nvrtc.compile_cubin(_TILE_CUDA_SRC, sm_int)
                tmp_path = None
                try:
                    os.makedirs(cache_dir, exist_ok=True)
                    tmp_path = f"{cache_path}.tmp.{os.getpid()}"
                    with open(tmp_path, "wb") as fh:
                        fh.write(cubin)
                        fh.flush()
                        try:
                            os.fsync(fh.fileno())
                        except OSError:
                            pass
                    os.replace(tmp_path, cache_path)
                    tmp_path = None
                except Exception as exc:
                    logger.warning(
                        "写入 NVRTC 磁盘缓存失败，降级为仅进程内缓存: %s (%s)",
                        cache_path, exc)
                finally:
                    if tmp_path:
                        try:
                            os.remove(tmp_path)
                        except OSError:
                            pass
                loaded = _tile_load_module_bytes(drv, cubin, _TILE_KERNEL_NAMES)
                logger.info("NVRTC 逐瓦片 kernel 已就绪（%s）", cache_path)

            module, funcs, image_buf = loaded
            mod = _TileModule(drv, module, funcs, image_buf, cache_path)
            _TILE_MODULES[key] = mod
            return mod
        finally:
            if changed_dev and prev_dev is not None:
                try:
                    torch.cuda.set_device(int(prev_dev))
                except Exception:
                    pass


def _tile_forward_impl(ctx, mod: _TileModule, positions, cov3d, opacities,
                       sh_coeffs, view_matrix, K, background,
                       sh_degree: int, radius_max: int,
                       H: int, W: int, dev_idx: int):
    dev = positions.device
    N = int(positions.shape[0])
    S = int(sh_coeffs.shape[1])
    tiles_x = (W + _TILE_SIZE - 1) // _TILE_SIZE
    tiles_y = (H + _TILE_SIZE - 1) // _TILE_SIZE
    num_tiles = tiles_x * tiles_y
    view_cols = int(view_matrix.shape[1])
    K_cols = int(K.shape[1])
    bg_vals = background.contiguous()
    stream = torch.cuda.current_stream(dev).cuda_stream

    mu_u = torch.empty(N, dtype=torch.float32, device=dev)
    mu_v = torch.empty(N, dtype=torch.float32, device=dev)
    conic = torch.empty((N, 3), dtype=torch.float32, device=dev)
    color = torch.empty((N, 3), dtype=torch.float32, device=dev)
    bbox = torch.empty((N, 4), dtype=torch.int32, device=dev)
    flags = torch.zeros(N, dtype=torch.int32, device=dev)
    depth = torch.empty(N, dtype=torch.float32, device=dev)
    tile_counts = torch.zeros(num_tiles, dtype=torch.int32, device=dev)
    total_valid = torch.zeros(1, dtype=torch.int32, device=dev)

    mod.launch(
        "gs_tile_preprocess",
        ((N + _TILE_BATCH - 1) // _TILE_BATCH, 1, 1),
        (_TILE_BATCH, 1, 1),
        [
            positions, cov3d, sh_coeffs, view_matrix, K,
            mu_u, mu_v, conic, color, bbox, flags, depth, tile_counts, total_valid,
            N, S, sh_degree, H, W, tiles_x, tiles_y, radius_max,
            view_cols, K_cols,
        ],
        stream,
    )

    counts_cum = torch.cumsum(tile_counts, dim=0, dtype=torch.int32)
    offsets = counts_cum - tile_counts
    meta = torch.stack([total_valid[0], counts_cum[-1]]).cpu().tolist()
    total_valid_i = int(meta[0])
    total_entries = int(meta[1])

    ctx._tile_mode = 2
    ctx.image_height = H
    ctx.image_width = W
    ctx.sh_degree = sh_degree
    ctx.sh_count = S
    ctx.view_cols = view_cols
    ctx.K_cols = K_cols

    if total_valid_i == 0:
        ctx._tile_mode = 0
        ctx.save_for_backward(
            positions, cov3d, opacities, sh_coeffs, view_matrix, K, bg_vals)
        out_color = torch.zeros((H, W, 3), dtype=torch.float32, device=dev)
        out_alpha = torch.zeros((H, W), dtype=torch.float32, device=dev)
        return out_color, out_alpha

    if total_entries == 0:
        ctx._tile_mode = 1
        ctx.save_for_backward(
            positions, cov3d, opacities, sh_coeffs, view_matrix, K, bg_vals)
        out_color = bg_vals.view(1, 1, 3).expand(H, W, 3).contiguous()
        out_alpha = torch.zeros((H, W), dtype=torch.float32, device=dev)
        return out_color, out_alpha

    cursor = torch.zeros(num_tiles, dtype=torch.int32, device=dev)
    keys = torch.empty(total_entries, dtype=torch.int64, device=dev)
    unsorted_idx = torch.empty(total_entries, dtype=torch.int32, device=dev)
    mod.launch(
        "gs_tile_fill",
        ((N + _TILE_BATCH - 1) // _TILE_BATCH, 1, 1),
        (_TILE_BATCH, 1, 1),
        [bbox, flags, depth, offsets, cursor, unsorted_idx, keys, N, tiles_x],
        stream,
    )

    order = torch.argsort(keys)
    sorted_idx = unsorted_idx[order]

    out_color = torch.empty((H, W, 3), dtype=torch.float32, device=dev)
    out_alpha = torch.empty((H, W), dtype=torch.float32, device=dev)
    out_logT = torch.empty((H, W), dtype=torch.float32, device=dev)
    mod.launch(
        "gs_tile_render_fwd",
        (num_tiles, 1, 1),
        (_TILE_BATCH, 1, 1),
        [
            mu_u, mu_v, conic, color, opacities, bbox, offsets, tile_counts,
            sorted_idx, bg_vals,
            out_color, out_alpha, out_logT,
            H, W, tiles_x, tiles_y,
        ],
        stream,
    )

    ctx.save_for_backward(
        positions, cov3d, opacities, sh_coeffs, view_matrix, K, bg_vals,
        mu_u, mu_v, conic, color, bbox, offsets, tile_counts, sorted_idx,
        out_alpha, out_logT,
    )
    return out_color, out_alpha


class _TileRasterFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positions, cov3d, opacities, sh_coeffs, view_matrix, K,
                background, sh_degree, radius_max, width, height):
        dev_idx = positions.device.index
        if dev_idx is None:
            dev_idx = int(torch.cuda.current_device())
        dev_idx = int(dev_idx)
        prev_dev = _tile_enter_device(dev_idx)
        try:
            mod = _tile_get_module(dev_idx)
            return _tile_forward_impl(
                ctx, mod, positions, cov3d, opacities, sh_coeffs, view_matrix, K,
                background, int(sh_degree), int(radius_max),
                int(height), int(width), dev_idx)
        finally:
            _tile_exit_device(prev_dev, dev_idx)

    @staticmethod
    def backward(ctx, grad_color, grad_alpha):
        mode = getattr(ctx, "_tile_mode", 2)
        saved = ctx.saved_tensors
        if mode == 0 or mode == 1:
            positions, cov3d, opacities, sh_coeffs, view_matrix, K, bg_vals = saved[:7]
            if mode == 0:
                d_bg = torch.zeros_like(bg_vals)
            else:
                if grad_color is not None:
                    d_bg = grad_color.reshape(-1, 3).sum(dim=0)
                else:
                    d_bg = torch.zeros_like(bg_vals)
            return (
                torch.zeros_like(positions),
                torch.zeros_like(cov3d),
                torch.zeros_like(opacities),
                torch.zeros_like(sh_coeffs),
                torch.zeros_like(view_matrix),
                torch.zeros_like(K),
                d_bg,
                None, None, None, None,
            )

        (positions, cov3d, opacities, sh_coeffs, view_matrix, K, bg_vals,
         mu_u, mu_v, conic, color, bbox, offsets, tile_counts, sorted_idx,
         out_alpha, out_logT) = saved

        dev = positions.device
        dev_idx = dev.index
        if dev_idx is None:
            dev_idx = int(torch.cuda.current_device())
        dev_idx = int(dev_idx)
        prev_dev = _tile_enter_device(dev_idx)
        try:
            mod = _tile_get_module(dev_idx)
            if grad_color is not None and not grad_color.is_contiguous():
                grad_color = grad_color.contiguous()
            if grad_alpha is not None and not grad_alpha.is_contiguous():
                grad_alpha = grad_alpha.contiguous()

            H = int(ctx.image_height)
            W = int(ctx.image_width)
            tiles_x = (W + _TILE_SIZE - 1) // _TILE_SIZE
            tiles_y = (H + _TILE_SIZE - 1) // _TILE_SIZE
            num_tiles = tiles_x * tiles_y
            N = int(positions.shape[0])
            S = int(ctx.sh_count)
            sh_degree = int(ctx.sh_degree)
            view_cols = int(ctx.view_cols)
            K_cols = int(ctx.K_cols)
            stream = torch.cuda.current_stream(dev).cuda_stream

            g_proj = torch.zeros((N, 9), dtype=torch.float32, device=dev)
            g_bg = torch.zeros((3,), dtype=torch.float32, device=dev)
            mod.launch(
                "gs_tile_render_bwd",
                (num_tiles, 1, 1),
                (_TILE_BATCH, 1, 1),
                [
                    mu_u, mu_v, conic, color, opacities, bbox, offsets, tile_counts,
                    sorted_idx, bg_vals, out_alpha, out_logT,
                    grad_color, grad_alpha, g_proj, g_bg,
                    H, W, tiles_x, tiles_y,
                ],
                stream,
            )

            d_positions = torch.zeros_like(positions)
            d_cov3d = torch.zeros_like(cov3d)
            d_opacities = torch.zeros_like(opacities)
            d_sh = torch.zeros_like(sh_coeffs)
            d_view = torch.zeros_like(view_matrix)
            d_K = torch.zeros_like(K)
            mod.launch(
                "gs_tile_preprocess_bwd",
                ((N + _TILE_BATCH - 1) // _TILE_BATCH, 1, 1),
                (_TILE_BATCH, 1, 1),
                [
                    positions, cov3d, sh_coeffs, view_matrix, K, g_proj,
                    d_positions, d_cov3d, d_sh, d_opacities, d_view, d_K,
                    N, S, sh_degree, view_cols, K_cols,
                ],
                stream,
            )
            return (
                d_positions, d_cov3d, d_opacities, d_sh, d_view, d_K, g_bg,
                None, None, None, None,
            )
        finally:
            _tile_exit_device(prev_dev, dev_idx)


# ---------- 可微光栅化器 ----------
class DifferentiableRasterizer(nn.Module):
    """默认 NVRTC 逐瓦片 splatting（16×16 瓦片），异常时回退纯 PyTorch 逐像素实现。"""

    def __init__(self, image_width: int, image_height: int,
                 raster_chunk: int, radius_max: int,
                 backend: Optional[str] = None):
        super().__init__()
        self.image_width = image_width
        self.image_height = image_height
        self.raster_chunk = int(raster_chunk)
        self.radius_max = int(radius_max)
        self.max_span = 2 * self.radius_max + 1
        self._arange_cache: Optional[tuple] = None
        raw_backend = backend if backend is not None else os.environ.get(
            "GAUSSIAN_RASTER_BACKEND", "auto")
        mode = str(raw_backend).strip().lower()
        if mode not in ("auto", "nvrtc", "pytorch"):
            logger.warning("未知光栅化后端 %r，改用 auto。", raw_backend)
            mode = "auto"
        self.backend = mode
        self._nvrtc_disabled = False

    @classmethod
    def from_config(cls, image_width: int, image_height: int,
                    config: RenderConfig) -> "DifferentiableRasterizer":
        return cls(image_width, image_height,
                   raster_chunk=config.raster_chunk,
                   radius_max=config.radius_max)

    def _get_aranges(self, device, dtype):
        cache = self._arange_cache
        if cache is None or cache[0].device != device or cache[0].dtype != dtype:
            cache = (torch.arange(self.max_span, device=device, dtype=dtype),
                     torch.arange(self.max_span, device=device, dtype=dtype))
            self._arange_cache = cache
        return cache

    def _zero_output(self, positions, opacities, H, W):
        """N=0 或无有效高斯时的零输出，保持计算图连接。"""
        link = (positions.sum() if positions.numel() > 0 else opacities.sum()) * 0.0
        zero = link.view(1, 1, 1).expand(H, W, 3)
        alpha = link.view(1, 1).expand(H, W)
        return zero, alpha

    def _nvrtc_backend_applicable(self, positions, cov3d, opacities, sh_coeffs,
                                  view_matrix, K, background, sh_degree) -> bool:
        if self.backend == "pytorch" or self._nvrtc_disabled:
            return False
        if not isinstance(sh_degree, int) or sh_degree < 0 or sh_degree > 3:
            return False
        if positions.ndim != 2 or positions.shape[1] != 3:
            return False
        N = int(positions.shape[0])
        if N <= 0 or self.image_width <= 0 or self.image_height <= 0:
            return False
        if not positions.is_cuda:
            return False
        dev = positions.device
        for t in (positions, cov3d, opacities, sh_coeffs, view_matrix, K):
            if not isinstance(t, torch.Tensor) or t.device != dev:
                return False
            if t.dtype != torch.float32 or not t.is_contiguous():
                return False
        if not isinstance(background, torch.Tensor) or background.device != dev:
            return False
        if background.dtype != torch.float32 or background.shape != (3,):
            return False
        if cov3d.shape != (N, 3, 3) or opacities.shape != (N,):
            return False
        if sh_coeffs.ndim != 3 or sh_coeffs.shape[0] != N or sh_coeffs.shape[2] != 3:
            return False
        basis_count = (sh_degree + 1) ** 2
        if sh_coeffs.shape[1] < basis_count:
            return False
        if view_matrix.ndim != 2 or view_matrix.shape[0] < 3 or view_matrix.shape[1] < 4:
            return False
        if K.ndim != 2 or K.shape[0] < 2 or K.shape[1] < 3:
            return False
        return True

    def _clamp_pytorch_radius(self) -> None:
        if self.radius_max > _PYTORCH_FALLBACK_RADIUS_MAX:
            self.radius_max = _PYTORCH_FALLBACK_RADIUS_MAX
            self.max_span = 2 * self.radius_max + 1
            self._arange_cache = None

    def forward(self, positions, cov3d, opacities, sh_coeffs, view_matrix, K,
                background, sh_degree=3):
        if self._nvrtc_backend_applicable(
                positions, cov3d, opacities, sh_coeffs, view_matrix, K,
                background, sh_degree):
            try:
                return _TileRasterFn.apply(
                    positions, cov3d, opacities, sh_coeffs, view_matrix, K,
                    background, int(sh_degree), self.radius_max,
                    self.image_width, self.image_height)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                self._nvrtc_disabled = True
                self._clamp_pytorch_radius()
                logger.warning(
                    "NVRTC 逐瓦片后端不可用或执行失败，已禁用并回退纯 PyTorch 光栅化器"
                    "（radius_max 降为 %d）: %s",
                    self.radius_max, exc)
        elif self.radius_max > 5 and self.image_width > 0 and self.image_height > 0:
            # 强制/退化走 PyTorch（含 CPU / 非适用输入 / 输入不连续等）时钳到保守半径
            try:
                has_gauss = len(positions) > 0
            except Exception:
                has_gauss = True
            if has_gauss:
                self._clamp_pytorch_radius()
        return self._forward_pytorch(
            positions, cov3d, opacities, sh_coeffs, view_matrix, K, background,
            sh_degree=sh_degree)

    def _forward_pytorch(self, positions, cov3d, opacities, sh_coeffs, view_matrix, K,
                         background, sh_degree=3):
        N = positions.shape[0]
        H, W = self.image_height, self.image_width
        max_span = self.max_span
        chunk = self.raster_chunk
        radius_max = self.radius_max

        if N == 0:
            return self._zero_output(positions, opacities, H, W)

        R_cam = view_matrix[:3, :3]
        t_cam = view_matrix[:3, 3]
        cam_positions = positions @ R_cam.T + t_cam
        cam_cov = R_cam @ cov3d @ R_cam.T
        center_world = -R_cam.T @ t_cam

        fx = K[0, 0]; fy = K[1, 1]; cx = K[0, 2]; cy = K[1, 2]
        z = cam_positions[:, 2].clamp(min=0.01)
        x_c = cam_positions[:, 0]; y_c = cam_positions[:, 1]
        u = fx * (x_c / z) + cx
        v = fy * (y_c / z) + cy

        # 2D 协方差（保留梯度）
        B = torch.zeros(N, 2, 3, dtype=cov3d.dtype, device=cov3d.device)
        B[:, 0, 0] = fx / z
        B[:, 0, 2] = -fx * x_c / (z * z)
        B[:, 1, 1] = fy / z
        B[:, 1, 2] = -fy * y_c / (z * z)
        cov2d = (B @ cam_cov) @ B.transpose(1, 2)

        # tile 半径与有效性：仅用于索引，不需梯度
        with torch.no_grad():
            a = cov2d[:, 0, 0].detach()
            c = cov2d[:, 1, 1].detach()
            b = cov2d[:, 0, 1].detach()
            det = a * c - b * b
            trace = a + c
            disc = torch.clamp(trace ** 2 - 4 * det, min=1e-8)
            sigma = torch.sqrt(0.5 * (trace + torch.sqrt(disc)) + 1e-6)
            radius = (sigma * 3.0).ceil().int().clamp(max=radius_max)
            valid = (z.detach() > 0.01) & (radius > 0) & (radius < 1000)

        u_v = u[valid]; v_v = v[valid]; r_v = radius[valid]
        cov2d_v = cov2d[valid]
        op_v = opacities[valid]
        depth_v = cam_positions[valid][:, 2]
        if u_v.shape[0] == 0:
            return self._zero_output(positions, opacities, H, W)

        with torch.no_grad():
            order = torch.argsort(depth_v)

        u_s = u_v[order]; v_s = v_v[order]; r_s = r_v[order]
        cov2d_s = cov2d_v[order]; opa_s = op_v[order]

        dirs = F.normalize(positions[valid][order] - center_world, dim=-1)
        colors = eval_sh(sh_degree, sh_coeffs[valid][order], dirs)

        # 零标量，仅用于保持计算图连接
        link = positions.sum() * 0.0

        mu_u = u_s; mu_v = v_s; rad = r_s
        A = cov2d_s[:, 0, 0]; B_ = cov2d_s[:, 0, 1]; C = cov2d_s[:, 1, 1]
        opa = opa_s; col = colors

        with torch.no_grad():
            y_min = (mu_v - rad).clamp(min=0).int()
            y_max = (mu_v + rad + 1).clamp(max=H).int()
            x_min = (mu_u - rad).clamp(min=0).int()
            x_max = (mu_u + rad + 1).clamp(max=W).int()
            valid_b = (y_min < y_max) & (x_min < x_max)

        y_min_b = y_min[valid_b]; y_max_b = y_max[valid_b]
        x_min_b = x_min[valid_b]; x_max_b = x_max[valid_b]
        mu_u_b = mu_u[valid_b]; mu_v_b = mu_v[valid_b]
        A_b = A[valid_b]; B_b = B_[valid_b]; C_b = C[valid_b]
        opa_b = opa[valid_b]; col_b = col[valid_b]
        batch_n = y_min_b.shape[0]

        if batch_n == 0:
            zero_alpha = link.view(1, 1).expand(H, W)
            zero_color = link.view(1, 1, 1).expand(H, W, 3)
            return (zero_color + background.view(1, 1, 3) * (1.0 - zero_alpha.unsqueeze(-1)),
                    zero_alpha)

        det_inv = 1.0 / (A_b * C_b - B_b * B_b + 1e-6)
        inv_A = det_inv * C_b; inv_B = -det_inv * B_b; inv_C = det_inv * A_b

        HpW = H * W
        device = colors.device
        acc = torch.zeros(HpW, 4, dtype=torch.float32, device=device)

        arange_h, arange_w = self._get_aranges(device, torch.float32)

        n_chunks = (batch_n + chunk - 1) // chunk

        # 先在 GPU 上按 chunk 求最大 span，再一次性 D2H 取回
        pad_len = n_chunks * chunk - batch_n
        with torch.no_grad():
            sizes_h = (y_max_b - y_min_b).clamp(max=max_span)
            sizes_w = (x_max_b - x_min_b).clamp(max=max_span)
            if pad_len > 0:
                sizes_h = F.pad(sizes_h, (0, pad_len))
                sizes_w = F.pad(sizes_w, (0, pad_len))
            meta = torch.stack([
                sizes_h.view(n_chunks, chunk).amax(dim=1),
                sizes_w.view(n_chunks, chunk).amax(dim=1),
            ], dim=1).cpu().numpy()
        h_list = meta[:, 0].tolist()
        w_list = meta[:, 1].tolist()

        for k in range(n_chunks):
            start = k * chunk
            end = min(start + chunk, batch_n)
            n_chunk = end - start
            max_h = h_list[k]
            max_w = w_list[k]
            if max_h == 0 or max_w == 0:
                continue

            y_lo_c = y_min_b[start:end]; y_hi_c = y_max_b[start:end]
            x_lo_c = x_min_b[start:end]; x_hi_c = x_max_b[start:end]
            mu_u_c = mu_u_b[start:end]; mu_v_c = mu_v_b[start:end]
            iA_c = inv_A[start:end]; iB_c = inv_B[start:end]; iC_c = inv_C[start:end]
            opa_c = opa_b[start:end]; col_c = col_b[start:end]

            # ---------- 阶段 1：索引、排序、分组（no_grad） ----------
            with torch.no_grad():
                gy = arange_h[:max_h].view(1, -1, 1)
                gx = arange_w[:max_w].view(1, 1, -1)
                gy_g = gy + y_lo_c.view(-1, 1, 1)
                gx_g = gx + x_lo_c.view(-1, 1, 1)

                y_valid = (gy_g >= y_lo_c.view(-1, 1, 1)) & (gy_g < y_hi_c.view(-1, 1, 1))
                x_valid = (gx_g >= x_lo_c.view(-1, 1, 1)) & (gx_g < x_hi_c.view(-1, 1, 1))
                valid_mask = y_valid & x_valid

                g_idx, y_idx, x_idx = torch.nonzero(valid_mask, as_tuple=True)
                if g_idx.shape[0] == 0:
                    continue
                y_abs = y_lo_c[g_idx] + y_idx
                x_abs = x_lo_c[g_idx] + x_idx
                y_coord = y_abs.float()
                x_coord = x_abs.float()
                pix = y_abs * W + x_abs

                # (H*W)*(n_chunk+1) 不溢出 int32 时用 int32 键（基数排序更快），
                # 高分辨率（如 4K）自动回退 int64
                key_scale = n_chunk + 1
                if HpW * key_scale < 2 ** 31 - 1:
                    pix_key = (pix * key_scale + g_idx).to(torch.int32)
                    pix_key_sorted, sort_idx = torch.sort(pix_key)
                    pix_sorted = (pix_key_sorted // key_scale).to(torch.int64)
                else:
                    pix_key = pix * key_scale + g_idx
                    pix_key_sorted, sort_idx = torch.sort(pix_key)
                    pix_sorted = pix_key_sorted // key_scale

                gauss_sorted = g_idx[sort_idx]
                y_coord_s = y_coord[sort_idx]
                x_coord_s = x_coord[sort_idx]

                # searchsorted 单 kernel 找出每个分组的起始位置
                group_start_pos = torch.searchsorted(
                    pix_sorted, pix_sorted, right=False)

            # ---------- 阶段 2：alpha 与混合（保留梯度） ----------
            mu_u_sel = mu_u_c[gauss_sorted]
            mu_v_sel = mu_v_c[gauss_sorted]
            iA_sel = iA_c[gauss_sorted]
            iB_sel = iB_c[gauss_sorted]
            iC_sel = iC_c[gauss_sorted]
            opa_sel = opa_c[gauss_sorted]
            col_sel = col_c[gauss_sorted]

            dx = x_coord_s - mu_u_sel
            dy = y_coord_s - mu_v_sel
            exponent = -(iA_sel * dx ** 2
                         + 2 * iB_sel * dx * dy
                         + iC_sel * dy ** 2) * 0.5
            exponent = exponent.clamp(max=0)
            a_sorted = exponent.exp() * opa_sel
            c_sorted = col_sel

            a_safe = a_sorted.clamp(max=1.0 - 1e-5)
            log_ta = torch.log1p(-a_safe)
            log_cum = torch.cumsum(log_ta, dim=0)
            log_cum_shift = torch.cat([
                torch.zeros(1, dtype=log_cum.dtype, device=log_cum.device),
                log_cum[:-1]])

            # 每个像素的透射率从分组边界开始累计，加上 chunk 外的 carry
            seg_offset = log_cum_shift[group_start_pos]
            log_T_before_chunk = log_cum_shift - seg_offset

            carry = acc[pix_sorted, 3]
            log_T_before = carry + log_T_before_chunk
            T_before = torch.exp(log_T_before.clamp(min=-50.0))
            weight = a_sorted * T_before

            payload = torch.cat([
                weight.unsqueeze(-1) * c_sorted,
                log_ta.unsqueeze(-1),
            ], dim=-1)
            acc.index_add_(0, pix_sorted, payload)

        # 直接由 acc 合成，省去 H×W 零基线物化
        out_color = (acc[:, :3] + link).reshape(H, W, 3)
        out_alpha = (1.0 - torch.exp(acc[:, 3].clamp(min=-50.0)) + link).reshape(H, W)

        out_color = out_color + background.view(1, 1, 3) * (1.0 - out_alpha.unsqueeze(-1))
        return out_color, out_alpha


# ---------- 损失函数 ----------
def compute_ssim_loss(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11,
                      kernel: Optional[torch.Tensor] = None) -> torch.Tensor:
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    channels = img1.shape[-1]
    if kernel is None:
        kernel = torch.ones((channels, 1, window_size, window_size),
                            dtype=img1.dtype, device=img1.device) / (window_size ** 2)
    x = img1.permute(2, 0, 1).unsqueeze(0)
    y = img2.permute(2, 0, 1).unsqueeze(0)
    mu_x = F.conv2d(x, kernel, padding=window_size // 2, groups=channels)
    mu_y = F.conv2d(y, kernel, padding=window_size // 2, groups=channels)
    mu_xx, mu_yy = mu_x ** 2, mu_y ** 2
    mu_xy = mu_x * mu_y
    sigma_xx = F.conv2d(x ** 2, kernel, padding=window_size // 2, groups=channels) - mu_xx
    sigma_yy = F.conv2d(y ** 2, kernel, padding=window_size // 2, groups=channels) - mu_yy
    sigma_xy = F.conv2d(x * y, kernel, padding=window_size // 2, groups=channels) - mu_xy
    ssim = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / \
           ((mu_xx + mu_yy + C1) * (sigma_xx + sigma_yy + C2))
    return 1.0 - ssim.mean()


class LossDivergenceError(Exception):
    pass


# ---------- 训练器 ----------
class Trainer:
    def __init__(self, gaussians: Gaussian3D, K: np.ndarray,
                 image_width: int, image_height: int, device: str = "cpu",
                 rasterizer: Optional[DifferentiableRasterizer] = None,
                 sh_degree: int = 3,
                 random_background: bool = True, train_focal: bool = True,
                 render_config: Optional[RenderConfig] = None,
                 max_gaussians: Optional[int] = None,
                 sh_warmup_steps: int = SH_WARMUP_STEPS,
                 ssim_warmup_steps: int = SSIM_WARMUP_STEPS, ssim_weight_max: float = SSIM_WEIGHT_MAX,
                 use_amp: bool = False,
                 use_lr_schedule: bool = USE_LR_SCHEDULE,
                 lr_decay_steps: int = LR_DECAY_STEPS, lr_decay_gamma: float = LR_DECAY_GAMMA,
                 grad_thresh_base: float = GRAD_THRESH_BASE, scale_thresh: float = SCALE_THRESH,
                 min_opacity: float = MIN_OPACITY, densify_every: int = DENSIFY_EVERY,
                 prune_every: int = PRUNE_EVERY):
        self.device = device
        self.image_height = image_height
        self.image_width = image_width

        cfg = render_config if render_config is not None else auto_tune_config(
            device=device, image_width=image_width, image_height=image_height)
        if max_gaussians is not None and max_gaussians != cfg.max_gaussians:
            cfg = replace(cfg, max_gaussians=int(max_gaussians))
        self.render_config = cfg

        self.gaussians = gaussians
        self.K = torch.from_numpy(K.astype(np.float32)).to(device)
        self.view_matrix = torch.eye(4, dtype=torch.float32, device=device)
        self.random_background = random_background
        self.train_focal = train_focal
        self.use_amp = use_amp and torch.cuda.is_available() and str(device).startswith("cuda")
        if self.use_amp:
            try:
                _scaler_cls = getattr(torch.amp, "GradScaler")
                self._scaler = _scaler_cls("cuda", enabled=True)
            except (AttributeError, TypeError):
                self._scaler = torch.cuda.amp.GradScaler(enabled=True)
        else:
            self._scaler = None
        self.sh_degree = min(sh_degree, 3)
        self.sh_warmup_steps = sh_warmup_steps
        self.ssim_warmup_steps = ssim_warmup_steps
        self.ssim_weight_max = ssim_weight_max

        if self.train_focal:
            self.fx = nn.Parameter(torch.tensor(K[0, 0], dtype=torch.float32, device=device))
            self.fy = nn.Parameter(torch.tensor(K[1, 1], dtype=torch.float32, device=device))
        else:
            self.fx = float(K[0, 0])
            self.fy = float(K[1, 1])

        self.cx = float(K[0, 2])
        self.cy = float(K[1, 2])

        self.lr_positions = LR_POSITIONS; self.lr_log_scales = LR_LOG_SCALES
        self.lr_opacities = LR_OPACITIES; self.lr_rotations = LR_ROTATIONS
        self.lr_sh = LR_SH; self.lr_focal = LR_FOCAL
        self.use_lr_schedule = use_lr_schedule
        self.lr_decay_steps = lr_decay_steps
        self.lr_decay_gamma = lr_decay_gamma
        self.current_step = 0
        self.last_frame_index = -1
        self.best_loss = float("inf")
        self.background = torch.rand(3, dtype=torch.float32, device=device)
        self._ssim_kernel = torch.ones((3, 1, 11, 11),
                                       dtype=torch.float32, device=device) / 121.0
        self.adaptive_density = AdaptiveDensityController(
            self, densify_every, prune_every, cfg.max_gaussians,
            grad_thresh_base, scale_thresh, min_opacity)

        if rasterizer is None:
            self.rasterizer = DifferentiableRasterizer.from_config(
                image_width, image_height, cfg)
        else:
            self.rasterizer = rasterizer

        if isinstance(self.rasterizer, DifferentiableRasterizer):
            use_nvrtc = (
                self.rasterizer.backend != "pytorch"
                and torch.cuda.is_available()
                and str(device).startswith("cuda")
                and self.render_config.source == "cuda-nvrtc"
            )
            if use_nvrtc:
                logger.info(
                    "使用 NVRTC 逐瓦片光栅化器（主路径，自动回退纯 PyTorch 逐像素；SH 最高 3 阶）。")
            else:
                logger.info("使用 PyTorch 逐像素光栅化器（SH 最高 3 阶）。")
        else:
            logger.info("使用自定义光栅化器（SH 最高 3 阶）。")

        self._update_tanfov()
        if self.gaussians.num_gaussians < 2000:
            densify_initial_gaussians(self.gaussians, expansion_factor=8, noise_scale=0.02)
            logger.info("[INIT] 已稠密化到 %d 个高斯", self.gaussians.num_gaussians)
        self._setup_optimizers()
        self._pre_train_cache_cleared = False
        self._nvrtc_cap_downgraded = False
        self._oom_reduced_max_gaussians = None

    def _setup_optimizers(self):
        self.optimizers = {}
        self.optimizers["positions"] = torch.optim.Adam([self.gaussians.positions], lr=self.lr_positions)
        self.optimizers["log_scales"] = torch.optim.Adam([self.gaussians.log_scales], lr=self.lr_log_scales)
        self.optimizers["opacities"] = torch.optim.Adam([self.gaussians.opacities_raw], lr=self.lr_opacities)
        self.optimizers["rotations"] = torch.optim.Adam([self.gaussians.rotations], lr=self.lr_rotations)
        self.optimizers["sh"] = torch.optim.Adam([self.gaussians.sh_coeffs], lr=self.lr_sh)
        focal_params = [self.fx, self.fy] if self.train_focal and isinstance(self.fx, nn.Parameter) else []
        if focal_params:
            self.optimizers["focal"] = torch.optim.Adam(focal_params, lr=self.lr_focal)

    _GAUSS_ATTR = {
        "positions": "positions", "log_scales": "log_scales",
        "opacities": "opacities_raw", "rotations": "rotations", "sh": "sh_coeffs",
    }

    def _cat_tensors_to_optimizer(self, new_tensors: Dict[str, torch.Tensor]) -> None:
        """把新高斯追加到各优化器参数尾部，同步扩展 Adam 动量。"""
        g = self.gaussians
        for name, opt in self.optimizers.items():
            if name not in new_tensors or name not in self._GAUSS_ATTR:
                continue
            t = new_tensors[name].detach()
            p = opt.param_groups[0]["params"][0]
            cat_p = torch.cat([p.detach(), t], dim=0).requires_grad_(True)
            setattr(g, self._GAUSS_ATTR[name], cat_p)
            opt.param_groups[0]["params"][0] = cat_p
            stored = opt.state.get(p)
            if stored is not None and "exp_avg" in stored:
                stored["exp_avg"] = torch.cat([stored["exp_avg"], torch.zeros_like(t)], dim=0)
                stored["exp_avg_sq"] = torch.cat([stored["exp_avg_sq"], torch.zeros_like(t)], dim=0)
                del opt.state[p]
                opt.state[cat_p] = stored

    def _prune_optimizer(self, mask: torch.Tensor) -> None:
        """按 mask 过滤各优化器参数，同步过滤 Adam 动量。"""
        g = self.gaussians
        for name, opt in self.optimizers.items():
            if name not in self._GAUSS_ATTR:
                continue
            p = opt.param_groups[0]["params"][0]
            new_p = p[mask].detach().requires_grad_(True)
            setattr(g, self._GAUSS_ATTR[name], new_p)
            opt.param_groups[0]["params"][0] = new_p
            stored = opt.state.get(p)
            if stored is not None and "exp_avg" in stored:
                stored["exp_avg"] = stored["exp_avg"][mask]
                stored["exp_avg_sq"] = stored["exp_avg_sq"][mask]
                del opt.state[p]
                opt.state[new_p] = stored

    def _update_lr(self):
        if not self.use_lr_schedule or self.lr_decay_steps <= 0:
            return
        if self.current_step % self.lr_decay_steps != 0:
            return
        decay = self.lr_decay_gamma ** (self.current_step // self.lr_decay_steps)
        for name, opt in self.optimizers.items():
            base = getattr(self, f"lr_{name}", 1e-4)
            new_lr = base * decay
            for pg in opt.param_groups:
                pg["lr"] = max(new_lr, 1e-7)

    def _update_tanfov(self):
        if self.train_focal:
            fx = self.fx.item() if isinstance(self.fx, torch.Tensor) else self.fx
            fy = self.fy.item() if isinstance(self.fy, torch.Tensor) else self.fy
        else:
            fx = self.fx if isinstance(self.fx, float) else float(self.fx)
            fy = self.fy if isinstance(self.fy, float) else float(self.fy)
        self.tanfovx = self.image_width / (2.0 * fx)
        self.tanfovy = self.image_height / (2.0 * fy)

    def effective_sh_degree(self) -> int:
        """按 warmup 阶段渐进启用 SH 阶数。"""
        if self.sh_warmup_steps <= 0:
            return self.sh_degree
        phase = self.current_step // max(1, self.sh_warmup_steps)
        return min(phase, self.sh_degree)

    def current_ssim_weight(self) -> float:
        if self.ssim_warmup_steps <= 0:
            return self.ssim_weight_max
        progress = min(1.0, self.current_step / self.ssim_warmup_steps)
        return self.ssim_weight_max * progress

    def step(self, target_image: Union[np.ndarray, torch.Tensor],
             camera_pose: Optional[np.ndarray] = None) -> float:
        """单步训练：渲染 → L1+SSIM → 反传 → 更新 → 密度自适应。"""
        if camera_pose is not None:
            self.view_matrix = torch.from_numpy(camera_pose.astype(np.float32)).to(self.device)

        if self.random_background:
            self.background = torch.randint(0, 2, (1,), device=self.device,
                                            dtype=torch.float32).expand(3)
        else:
            if not isinstance(self.background, torch.Tensor):
                self.background = torch.tensor(self.background, dtype=torch.float32, device=self.device)
            else:
                self.background = self.background.to(device=self.device, dtype=torch.float32)

        if isinstance(target_image, torch.Tensor):
            target = target_image.float().to(self.device)
        else:
            target = torch.from_numpy(target_image).float().to(self.device)
        if target.dim() == 3 and target.shape[0] == 3:
            target = target.permute(1, 2, 0)

        means3D = self.gaussians.positions
        opacities = self.gaussians.opacities
        sh_coeffs = self.gaussians.sh_coeffs

        eff_deg = self.effective_sh_degree()

        viewmat = self.view_matrix
        if self.train_focal and isinstance(self.fx, nn.Parameter):
            K = torch.eye(3, dtype=torch.float32, device=self.device)
            K[0, 2] = self.cx
            K[1, 2] = self.cy
            K[0, 0] = self.fx
            K[1, 1] = self.fy
        else:
            K = torch.zeros(3, 3, dtype=torch.float32, device=self.device)
            K[0, 0] = float(self.fx)
            K[1, 1] = float(self.fy)
            K[0, 2] = self.cx
            K[1, 2] = self.cy
            K[2, 2] = 1.0

        params_to_clip = [
            self.gaussians.positions, self.gaussians.log_scales,
            self.gaussians.opacities_raw, self.gaussians.rotations,
            self.gaussians.sh_coeffs
        ]
        if self.train_focal and isinstance(self.fx, nn.Parameter):
            params_to_clip.append(self.fx); params_to_clip.append(self.fy)

        amp_on = self.use_amp and self._scaler is not None
        if amp_on:
            assert self._scaler is not None
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                # 协方差与光栅化对精度敏感，强制关闭 autocast
                with torch.autocast(device_type="cuda", enabled=False):
                    cov3d = self.gaussians.cov3d
                    rendered, _ = self.rasterizer(
                        means3D, cov3d, opacities, sh_coeffs, viewmat, K,
                        self.background, sh_degree=eff_deg,
                    )
                if rendered.dim() == 3 and rendered.shape[0] == 3:
                    rendered = rendered.permute(1, 2, 0)
                l1_loss = F.l1_loss(rendered, target)
                ssim_loss = compute_ssim_loss(rendered, target, kernel=self._ssim_kernel)
                w_ssim = self.current_ssim_weight()
                loss = (1.0 - w_ssim) * l1_loss + w_ssim * ssim_loss

            for opt in self.optimizers.values():
                opt.zero_grad()
            self._scaler.scale(loss).backward()
            # 只对存在梯度的优化器 unscale，避免未初始化状态报错
            has_grad = [
                any(p.grad is not None for grp in opt.param_groups for p in grp["params"])
                for opt in self.optimizers.values()
            ]
            for (opt, hg) in zip(self.optimizers.values(), has_grad):
                if hg:
                    self._scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params_to_clip, max_norm=GRAD_CLIP_NORM)
            for (opt, hg) in zip(self.optimizers.values(), has_grad):
                if hg:
                    self._scaler.step(opt)
            self._scaler.update()
        else:
            cov3d = self.gaussians.cov3d
            rendered, _ = self.rasterizer.forward(
                means3D, cov3d, opacities, sh_coeffs, viewmat, K, self.background,
                sh_degree=eff_deg
            )
            if rendered.dim() == 3 and rendered.shape[0] == 3:
                rendered = rendered.permute(1, 2, 0)

            l1_loss = F.l1_loss(rendered, target)
            ssim_loss = compute_ssim_loss(rendered, target, kernel=self._ssim_kernel)
            w_ssim = self.current_ssim_weight()
            loss = (1.0 - w_ssim) * l1_loss + w_ssim * ssim_loss

            for opt in self.optimizers.values():
                opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_to_clip, max_norm=GRAD_CLIP_NORM)
            for opt in self.optimizers.values():
                opt.step()

        self.current_step += 1
        self._update_lr()
        loss_val = float(loss.item())

        # 释放本步大张量，避免稠密化瞬时峰值叠加 cov3d/渲染图/目标图
        del cov3d, rendered, target, l1_loss, ssim_loss, loss
        del opacities, means3D, sh_coeffs, params_to_clip

        # NVRTC 运行期意外回退：同步把高斯上限降到 PyTorch 回退档位，避免慢路径大上限
        if (isinstance(self.rasterizer, DifferentiableRasterizer)
                and getattr(self.rasterizer, "_nvrtc_disabled", False)
                and not self._nvrtc_cap_downgraded):
            self._nvrtc_cap_downgraded = True
            if self.render_config.source == "cuda-nvrtc":
                legacy = _tune_for_gpu(max(float(self.render_config.hardware_gb), 0.0))
                old_cap = int(self.adaptive_density.max_gaussians)
                fb_cap = min(old_cap, int(legacy.max_gaussians))
                if fb_cap < old_cap:
                    self.adaptive_density.max_gaussians = fb_cap
                    self.render_config = replace(self.render_config, max_gaussians=fb_cap)
                    logger.warning(
                        "[NVRTC 回退] 高斯上限 %d → %d（PyTorch 回退档位）",
                        old_cap, fb_cap,
                    )
                    if self.gaussians.num_gaussians > fb_cap:
                        n_pr = self.adaptive_density.prune(enforce_cap=True)
                        self.adaptive_density._cadence = 0
                        logger.warning("[NVRTC 回退] 已裁剪 %d 个高斯，剩余 %d 个",
                                       n_pr, self.gaussians.num_gaussians)

        if self.adaptive_density is not None:
            self.adaptive_density.step()
        return loss_val

    def train_epoch(self, frames_iter, camera_poses: List[Optional[np.ndarray]],
                    stop_event: Optional[threading.Event] = None,
                    loss_threshold: float = LOSS_THRESHOLD,
                    checkpoint_path: Optional[str] = None,
                    start_frame: int = 0,
                    progress_callback: Optional[Callable[[int, int, float], None]] = None) -> float:
        """遍历所有帧训练一轮；None 位姿的帧跳过。"""
        total_loss = 0.0
        processed_count = 0

        try:
            total_frames = len(frames_iter)  # type: ignore[arg-type]
        except TypeError:
            total_frames = len(camera_poses)

        try:
            if not self._pre_train_cache_cleared:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self._pre_train_cache_cleared = True

            for i, frame in enumerate(frames_iter):
                if i < start_frame:
                    continue

                if stop_event and stop_event.is_set():
                    raise KeyboardInterrupt("Stopped by user")
                if isinstance(frame, str):
                    frame = _load_frame_from_path(frame)
                pose = camera_poses[i] if i < len(camera_poses) else None
                if pose is None:
                    continue
                loss = self.step(frame, pose)
                self.last_frame_index = i
                total_loss += loss
                processed_count += 1

                if progress_callback is not None:
                    progress_callback(i + 1, total_frames, loss)

                if checkpoint_path and self.current_step % CHECKPOINT_INTERVAL_STEPS == 0:
                    self.save_training_state(checkpoint_path)
                if loss_threshold and loss > loss_threshold:
                    if checkpoint_path:
                        self.save_training_state(checkpoint_path)
                    raise LossDivergenceError(
                        f"Loss {loss:.4f} > threshold {loss_threshold} at frame {i+1}")

            avg_loss = total_loss / max(processed_count, 1)
            if checkpoint_path:
                self.save_training_state(checkpoint_path)
            return avg_loss
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def save_training_state(self, path: str) -> None:
        """把参数、优化器状态、渲染配置等全部落盘。"""
        if self.train_focal:
            fx_val = self.fx.item() if isinstance(self.fx, torch.Tensor) else self.fx
            fy_val = self.fy.item() if isinstance(self.fy, torch.Tensor) else self.fy
        else:
            fx_val = self.fx if isinstance(self.fx, float) else float(self.fx)
            fy_val = self.fy if isinstance(self.fy, float) else float(self.fy)

        state = {
            "gaussian_params": {
                "positions": self.gaussians.positions.detach().cpu(),
                "log_scales": self.gaussians.log_scales.detach().cpu(),
                "opacities_raw": self.gaussians.opacities_raw.detach().cpu(),
                "rotations": self.gaussians.rotations.detach().cpu(),
                "sh_coeffs": self.gaussians.sh_coeffs.detach().cpu(),
            },
            "optimizer_states": {name: opt.state_dict() for name, opt in self.optimizers.items()},
            "step_count": self.current_step,
            "last_frame_index": self.last_frame_index,
            "best_loss": self.best_loss,
            "background": self.background.detach().cpu(),
            "adaptive_density": {
                "step_count": self.adaptive_density._step_count,
                "cadence": self.adaptive_density._cadence,
                "opacity_accum": self.adaptive_density._opacity_accum.detach().cpu()
                if self.adaptive_density._opacity_accum is not None else None,
                "grad_accum": self.adaptive_density._grad_accum.detach().cpu()
                if self.adaptive_density._grad_accum is not None else None,
                "max_gaussians": self.adaptive_density.max_gaussians,
            },
            "sh_degree": self.sh_degree,
            "train_focal": self.train_focal,
            "fx": fx_val,
            "fy": fy_val,
            "sh_warmup_steps": self.sh_warmup_steps,
            "ssim_warmup_steps": self.ssim_warmup_steps,
            "ssim_weight_max": self.ssim_weight_max,
            "use_lr_schedule": self.use_lr_schedule,
            "lr_decay_steps": self.lr_decay_steps,
            "lr_decay_gamma": self.lr_decay_gamma,
            "grad_thresh_base": self.adaptive_density.grad_thresh_base,
            "scale_thresh": self.adaptive_density.scale_thresh,
            "min_opacity": self.adaptive_density.min_opacity,
            "densify_every": self.adaptive_density.densify_every,
            "prune_every": self.adaptive_density.prune_every,
            "oom_max_gaussians": getattr(self, "_oom_reduced_max_gaussians", None),
            "render_config": {
                "raster_chunk": self.render_config.raster_chunk,
                "radius_max": self.render_config.radius_max,
                "max_gaussians": self.render_config.max_gaussians,
                "source": self.render_config.source,
                "hardware_gb": self.render_config.hardware_gb,
            },
        }
        torch.save(state, path)

    def _release_training_state(self) -> None:
        """释放参数与优化器状态，便于加载新权重前腾出显存。"""
        g = self.gaussians
        dev = g.positions.device
        g.positions = torch.empty(0, 3, device=dev)
        g.log_scales = torch.empty(0, 3, device=dev)
        g.opacities_raw = torch.empty(0, device=dev)
        g.rotations = torch.empty(0, 4, device=dev)
        g.sh_coeffs = torch.empty(0, 16, 3, device=dev)
        if hasattr(self, "optimizers"):
            self.optimizers.clear()
        ad = self.adaptive_density
        ad._opacity_accum = None
        ad._grad_accum = None
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    def load_training_state(self, path: str, device: str = "cpu") -> None:
        """从检查点恢复训练状态；超上限高斯先在 CPU 上裁剪，避免大检查点在小显存上 OOM。"""
        device = torch.device(device)

        state = torch.load(path, map_location="cpu", weights_only=False)
        saved_oom = state.get("oom_max_gaussians")
        if (saved_oom is not None and self.adaptive_density is not None
                and self.render_config.source == "cuda-nvrtc"):
            try:
                oom_cap = int(saved_oom)
            except (TypeError, ValueError):
                oom_cap = 0
            cur_cap = int(self.adaptive_density.max_gaussians)
            if oom_cap > 0:
                self._oom_reduced_max_gaussians = oom_cap
                if oom_cap < cur_cap:
                    self.adaptive_density.max_gaussians = oom_cap
                    self.render_config = replace(self.render_config, max_gaussians=oom_cap)
                    logger.warning("[load] 沿用检查点 OOM 下调上限：%d → %d", cur_cap, oom_cap)
        self._release_training_state()

        g = self.gaussians

        gp = state.pop("gaussian_params")
        ad_state_pre = state.get("adaptive_density")
        cap = int(self.adaptive_density.max_gaussians) if self.adaptive_density is not None else 0
        n_loaded = int(gp["positions"].shape[0])
        if cap > 0 and n_loaded > cap:
            cap = max(1, cap)
            remove = n_loaded - cap
            oa = ad_state_pre.get("opacity_accum") if isinstance(ad_state_pre, dict) else None
            sc = (max(1, int(ad_state_pre.get("step_count", 1)))
                  if isinstance(ad_state_pre, dict) else 1)
            if isinstance(oa, torch.Tensor) and oa.ndim > 0 and oa.shape[0] == n_loaded:
                avg_op = oa.float() / sc
            else:
                avg_op = torch.sigmoid(gp["opacities_raw"].float())
            _, remove_idx = torch.topk(avg_op, k=remove, largest=False)
            keep = torch.ones(n_loaded, dtype=torch.bool)
            keep[remove_idx] = False
            for attr in ("positions", "log_scales", "opacities_raw", "rotations", "sh_coeffs"):
                if attr in gp:
                    gp[attr] = gp[attr][keep]
            opt_states_pre = state.get("optimizer_states", {})
            if isinstance(opt_states_pre, dict):
                for opt_sd in opt_states_pre.values():
                    if not isinstance(opt_sd, dict):
                        continue
                    for st in opt_sd.get("state", {}).values():
                        if not isinstance(st, dict):
                            continue
                        ea = st.get("exp_avg")
                        if isinstance(ea, torch.Tensor) and ea.ndim > 0 and ea.shape[0] == n_loaded:
                            st["exp_avg"] = ea[keep]
                            eas = st.get("exp_avg_sq")
                            if (isinstance(eas, torch.Tensor) and eas.ndim > 0
                                    and eas.shape[0] == n_loaded):
                                st["exp_avg_sq"] = eas[keep]
            if isinstance(ad_state_pre, dict):
                ad_state_pre["opacity_accum"] = None
                ad_state_pre["grad_accum"] = None
                ad_state_pre["step_count"] = 0
                ad_state_pre["cadence"] = 0
            n_keep = int(keep.sum().item())
            logger.info("[load] 加载前按当前上限 %d 裁剪 %d 个高斯（%d → %d）",
                        cap, n_loaded - n_keep, n_loaded, n_keep)
        for attr in ("positions", "log_scales", "opacities_raw", "rotations", "sh_coeffs"):
            t_cpu = gp.pop(attr)
            setattr(g, attr, t_cpu.to(device).requires_grad_(True))
            del t_cpu
        del gp

        self.current_step = state["step_count"]
        self.last_frame_index = state["last_frame_index"]
        self.best_loss = state["best_loss"]
        self.sh_degree = state["sh_degree"]
        self.train_focal = state["train_focal"]

        fx_val = state["fx"]; fy_val = state["fy"]
        if isinstance(fx_val, torch.Tensor):
            fx_val = fx_val.item()
        if isinstance(fy_val, torch.Tensor):
            fy_val = fy_val.item()
        fx_val = float(fx_val); fy_val = float(fy_val)

        if self.train_focal:
            self.fx = nn.Parameter(torch.tensor(fx_val, dtype=torch.float32, device=device))
            self.fy = nn.Parameter(torch.tensor(fy_val, dtype=torch.float32, device=device))
        else:
            self.fx = fx_val
            self.fy = fy_val

        self.sh_warmup_steps = state["sh_warmup_steps"]
        self.ssim_warmup_steps = state["ssim_warmup_steps"]
        self.ssim_weight_max = state["ssim_weight_max"]
        self.use_lr_schedule = state["use_lr_schedule"]
        self.lr_decay_steps = state["lr_decay_steps"]
        self.lr_decay_gamma = state["lr_decay_gamma"]
        self.background = state["background"].to(device).float()

        self._setup_optimizers()
        opt_states = state.pop("optimizer_states", {})
        for name, opt in self.optimizers.items():
            if name not in opt_states:
                continue
            sd_cpu = opt_states.pop(name)
            opt.load_state_dict(sd_cpu)
            del sd_cpu
        del opt_states

        ad = self.adaptive_density
        ad_state = state.pop("adaptive_density")
        ad._step_count = ad_state["step_count"]
        ad._cadence = ad_state["cadence"]
        oa = ad_state["opacity_accum"]
        ga = ad_state["grad_accum"]
        ad._opacity_accum = oa.to(device) if oa is not None else None
        ad._grad_accum = ga.to(device) if ga is not None else None
        saved_ad_max = ad_state.get("max_gaussians")
        ad.grad_thresh_base = state["grad_thresh_base"]
        ad.scale_thresh = state["scale_thresh"]  # setter 自动重算 log_scale_thresh
        ad.min_opacity = state["min_opacity"]
        ad.densify_every = state["densify_every"]
        ad.prune_every = state["prune_every"]
        del ad_state

        rcfg = state.pop("render_config", None)
        if rcfg is not None:
            # 渲染配置由当前设备/分辨率/手动参数决定，不用检查点里的旧值覆盖
            logger.info(
                "[load] 保留当前渲染配置：raster_chunk=%d radius_max=%d max_span=%d "
                "max_gaussians=%d（忽略检查点旧配置 radius_max=%s max_gaussians=%s/%s）",
                self.render_config.raster_chunk, self.render_config.radius_max,
                self.render_config.max_span, self.render_config.max_gaussians,
                rcfg.get("radius_max", "?"), rcfg.get("max_gaussians", "?"),
                saved_ad_max if saved_ad_max is not None else "?",
            )

        del state
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if (self.adaptive_density is not None
                and self.gaussians.num_gaussians > self.adaptive_density.max_gaussians):
            n_before = self.gaussians.num_gaussians
            n_pruned = self.adaptive_density.prune(enforce_cap=True)
            self.adaptive_density._cadence = 0
            logger.info(
                "[load] 当前高斯数 %d 超过上限 %d，已硬裁剪 %d 个，剩余 %d 个",
                n_before, self.adaptive_density.max_gaussians, n_pruned,
                self.gaussians.num_gaussians,
            )

        self._update_tanfov()
        self._pre_train_cache_cleared = False


# ---------- 密度自适应控制器 ----------
class AdaptiveDensityController:
    """梯度驱动的密度自适应：按 densify_every / prune_every 节奏分裂或复制、修剪高斯；常规修剪保护高梯度，target_remove/enforce_cap 硬裁剪不保护。"""

    def __init__(self, trainer: Trainer, densify_every: int = DENSIFY_EVERY,
                 prune_every: int = PRUNE_EVERY, max_gaussians: int = 300_000,
                 grad_thresh_base: float = GRAD_THRESH_BASE, scale_thresh: float = SCALE_THRESH,
                 min_opacity: float = MIN_OPACITY):
        self.trainer = trainer
        self.densify_every = densify_every
        self.prune_every = prune_every
        self.max_gaussians = max_gaussians
        self.grad_thresh_base = grad_thresh_base
        self._scale_thresh = scale_thresh
        # log 域尺度阈值：log(σ) > log(scale_thresh) 等价于 σ > scale_thresh
        self._log_scale_thresh = math.log(scale_thresh)
        self.min_opacity = min_opacity
        self._step_count = 0
        self._opacity_accum = None
        self._grad_accum = None
        self._cadence = 0

    @property
    def scale_thresh(self) -> float:
        return self._scale_thresh

    @scale_thresh.setter
    def scale_thresh(self, value: float) -> None:
        self._scale_thresh = value
        # 必须同步重算 log 阈值，否则 split_mask 会静默失效
        self._log_scale_thresh = math.log(value)

    @property
    def log_scale_thresh(self) -> float:
        return self._log_scale_thresh

    def step(self) -> None:
        """累积梯度 / 透明度，按节奏触发稠密化或修剪。"""
        self._step_count += 1
        self._cadence += 1
        g = self.trainer.gaussians
        n = g.num_gaussians
        if n == 0:
            return

        # 高斯数量变化时同步调整累积张量长度
        if self._opacity_accum is None:
            self._opacity_accum = torch.zeros(n, device=g.positions.device)
            self._grad_accum = torch.zeros(n, device=g.positions.device)
        elif self._opacity_accum.shape[0] != n:
            if n > self._opacity_accum.shape[0]:
                pad = torch.zeros(n - self._opacity_accum.shape[0], device=g.positions.device)
                self._opacity_accum = torch.cat([self._opacity_accum, pad])
                self._grad_accum = torch.cat([self._grad_accum, pad])
            else:
                self._opacity_accum = self._opacity_accum[:n]
                self._grad_accum = self._grad_accum[:n]

        with torch.no_grad():
            self._opacity_accum += g.opacities.detach()
            grad = g.positions.grad
            if grad is not None:
                self._grad_accum += grad.norm(dim=-1).detach()

        if self.should_densify():
            stats = self.densify()
            logger.info("[密度自适应][稠密化] 分裂 %d 个高斯, 复制 %d 个高斯",
                        stats["split"], stats["duplicate"])
        if self.should_prune():
            n_pruned = self.prune()
            if n_pruned > 0:
                logger.info("[密度自适应][修剪] 移除 %d 个高斯", n_pruned)

    def should_densify(self) -> bool:
        return self._cadence > 0 and self._cadence % self.densify_every == 0

    def should_prune(self) -> bool:
        return self._cadence > 0 and self._cadence % self.prune_every == 0

    def reset_accumulators(self) -> None:
        self._step_count = 0
        self._opacity_accum = None
        self._grad_accum = None

    def densify(self) -> Dict[str, int]:
        """按累计梯度与尺度分裂/复制高斯。"""
        g = self.trainer.gaussians
        n = g.num_gaussians
        stats = {"split": 0, "duplicate": 0}
        if n == 0 or self._step_count == 0:
            return stats

        avg_grad = self._grad_accum / max(1, self._step_count)
        avg_opacity = self._opacity_accum / max(1, self._step_count)

        nz_grad = avg_grad[avg_grad > 0]
        if nz_grad.numel() == 0:
            return stats
        # 60% 分位为 0 时改用 95% 分位
        grad_thresh = torch.quantile(nz_grad, 0.6)
        if grad_thresh <= 0:
            grad_thresh = torch.quantile(nz_grad, 0.95)
        if grad_thresh <= 0:
            return stats

        max_log_scale = torch.max(g.log_scales, dim=1).values
        split_mask = (avg_grad > grad_thresh) & (max_log_scale > self.log_scale_thresh) & (avg_opacity > 0.01)
        duplicate_mask = (avg_grad > grad_thresh) & ~split_mask & (avg_opacity > 0.01)
        split_idx = torch.where(split_mask)[0]
        dup_idx = torch.where(duplicate_mask)[0]
        n_split = split_idx.numel()
        n_dup = dup_idx.numel()

        if n_split == 0 and n_dup == 0:
            return stats

        device = g.positions.device
        dtype = g.positions.dtype

        if n_split > 0:
            base_pos = g.positions[split_idx].detach()
            base_log_scales = g.log_scales[split_idx].detach()
            base_opa = g.opacities_raw[split_idx].detach()
            base_rot = g.rotations[split_idx].detach()
            base_sh = g.sh_coeffs[split_idx].detach()
        if n_dup > 0:
            dup_pos = g.positions[dup_idx].detach()
            dup_log_scales = g.log_scales[dup_idx].detach()
            dup_opa = g.opacities_raw[dup_idx].detach()
            dup_rot = g.rotations[dup_idx].detach()
            dup_sh = g.sh_coeffs[dup_idx].detach()

        # 先把优化器状态裁剪到只保留待分裂高斯，避免 cat 后长度不匹配
        if n_split > 0:
            self.trainer._prune_optimizer(~split_mask)

        if n_split > 0:
            pos_parts: List[torch.Tensor] = []
            ls_parts: List[torch.Tensor] = []
            opa_parts: List[torch.Tensor] = []
            rot_parts: List[torch.Tensor] = []
            sh_parts: List[torch.Tensor] = []
            # 两个子代：位置抖动幅度 +1.0× / -0.5×，log 尺度分别加 log(0.8) / log(0.6)
            for scale_factor in [0.8, 0.6]:
                jitter = torch.randn(n_split, 3, device=device, dtype=dtype) * 0.001
                pos_parts.append(base_pos + jitter * (1.0 if scale_factor == 0.8 else -0.5))
                ls_parts.append(base_log_scales + np.log(scale_factor))
                opa_parts.append(base_opa + torch.randn(n_split, device=device, dtype=dtype) * 0.1)
                rot_parts.append(base_rot + torch.randn(n_split, 4, device=device, dtype=dtype) * 0.01)
                sh_parts.append(base_sh + torch.randn(n_split, base_sh.shape[1], base_sh.shape[2],
                                                      device=device, dtype=dtype) * 0.01)
            self.trainer._cat_tensors_to_optimizer({
                "positions": torch.cat(pos_parts, dim=0),
                "log_scales": torch.cat(ls_parts, dim=0),
                "opacities": torch.cat(opa_parts, dim=0),
                "rotations": torch.cat(rot_parts, dim=0),
                "sh": torch.cat(sh_parts, dim=0),
            })
            stats["split"] = n_split * 2

        if n_dup > 0:
            self.trainer._cat_tensors_to_optimizer({
                "positions": dup_pos + torch.randn(n_dup, 3, device=device, dtype=dtype) * 0.001,
                "log_scales": dup_log_scales,
                "opacities": dup_opa + torch.randn(n_dup, device=device, dtype=dtype) * 0.1,
                "rotations": dup_rot + torch.randn(n_dup, 4, device=device, dtype=dtype) * 0.01,
                "sh": dup_sh + torch.randn(n_dup, dup_sh.shape[1], dup_sh.shape[2],
                                           device=device, dtype=dtype) * 0.01,
            })
            stats["duplicate"] = n_dup

        self.reset_accumulators()

        n_current = g.num_gaussians
        if n_current > self.max_gaussians:
            self.prune(enforce_cap=True)
        return stats

    def prune(self, target_remove: Optional[int] = None, enforce_cap: bool = False) -> int:
        """按透明度阈值修剪高斯；enforce_cap=True 时硬裁剪到 max_gaussians。"""
        g = self.trainer.gaussians
        n = g.num_gaussians
        if n == 0:
            return 0

        if self._opacity_accum is not None:
            avg_opacity = self._opacity_accum / max(1, self._step_count)
        else:
            avg_opacity = g.opacities

        if enforce_cap:
            cap = max(1, int(self.max_gaussians))
            if n <= cap:
                return 0
            target_remove = n - cap

        if target_remove is not None and target_remove < n:
            vals, indices = torch.topk(avg_opacity, k=target_remove, largest=False)
            prune_mask = torch.zeros(n, dtype=torch.bool, device=g.positions.device)
            prune_mask[indices] = True
        else:
            prune_mask = avg_opacity < self.min_opacity
            # 保护梯度较高的高斯，避免误删正在优化的关键点
            if self._grad_accum is not None and n > 0:
                avg_grad = self._grad_accum / max(1, self._step_count)
                nz_grad = avg_grad[avg_grad > 0]
                if nz_grad.numel() > 0:
                    protect_thresh = torch.quantile(nz_grad, 0.5)
                    protect_mask = avg_grad > protect_thresh
                    prune_mask = prune_mask & ~protect_mask

        n_pruned = int(prune_mask.sum())
        if n_pruned == 0:
            return 0

        keep_mask = ~prune_mask
        self.trainer._prune_optimizer(keep_mask)
        # 硬裁剪时衰减幸存高斯的 Adam 动量，降低分布突变导致的发散风险
        if enforce_cap and n_pruned > 0:
            for opt in self.trainer.optimizers.values():
                for p, state in opt.state.items():
                    if "exp_avg" in state:
                        state["exp_avg"] *= 0.5
                        state["exp_avg_sq"] *= 0.5
        self.reset_accumulators()
        return n_pruned