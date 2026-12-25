"""
帧准备模块，支持两类输入：

- 视频：提取帧，支持三种策略——均匀采样（默认）、单阶段智能采样（清晰度 + 帧间变化门控）、
  两阶段智能采样（单阶段门控 + 粗位姿视差加权）。
- 图片集：读取文件夹内的图片，按文件名自然排序后整理为统一尺寸的帧序列。

同时提供帧缓存元数据构建与比对（`build_frame_meta` / `compare_frame_meta`）与
位姿估计参数元数据（`build_sfm_meta` / `compare_sfm_meta`），供 CLI 与 GUI 判断输入 /
SfM 参数变化并决定复用帧还是作废位姿与训练缓存。
"""

import hashlib
import logging
import os
import re
import tempfile
import shutil
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---------- 配置 ----------
DEFAULT_OPTICAL_FLOW_METHOD = "farneback"  # 或 "lk"
LK_WINDOW_SIZE = (15, 15)
LK_MAX_LEVEL = 3
LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
FARNEBACK_PARAMS = {
    "pyr_scale": 0.5,
    "levels": 3,
    "winsize": 15,
    "iterations": 3,
    "poly_n": 5,
    "poly_sigma": 1.2,
    "flags": 0,
}

# 打分阶段目标采样帧数（约 MAX_SCORE_SAMPLES 个），用于控制耗时
MAX_SCORE_SAMPLES = 100

# 打分时缩放后的最大边长，保证不同视频间分数尺度可比
SCORE_MAX_SIDE = 480

# 门控分位数：剔除分数最低的对应比例
SHARPNESS_QUANTILE = 0.05
FLOW_QUANTILE = 0.05

# 门控相对下限：阈值不低于中位数的对应比例
SHARPNESS_MEDIAN_RATIO = 0.08
FLOW_MEDIAN_RATIO = 0.08

# 时间覆盖兜底：每个时间分箱尽量补足到 min_per_bin 个通过帧（分箱本身不足时取全箱）
TIME_COVERAGE_BINS = 20
TIME_COVERAGE_MIN_PER_BIN = 12

# 最终选择的时间分层段数。各段均分名额，避免低权重段被跳过。
SELECT_BINS = 20

# 两阶段粗提取帧数
COARSE_FRAMES = 40

# 图片集输入支持的扩展名（小写）
IMAGE_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp",
)

# 默认缩放：视频抽帧 0.5，图片集保持原分辨率 1.0
DEFAULT_VIDEO_SCALE = 0.5
DEFAULT_IMAGE_SCALE = 1.0


# ---------- 公共入口 ----------
def extract_frames(
    video_path: str,
    output_dir: str,
    *,
    fps: float = 15.0,
    scale: float = 0.5,
    min_frames: int = 30,
    max_frames: int = 200,
    smart_sampling: bool = False,
    two_stage: bool = False,
    poses_output_dir: Optional[str] = None,
    optical_flow_method: str = DEFAULT_OPTICAL_FLOW_METHOD,
    feature_type: str = "orb",
) -> List[str]:
    """从视频提取帧。

    参数：
        video_path: 输入视频路径。
        output_dir: 输出 PNG 帧目录。
        fps: 目标采样率（仅用于计算目标帧数）。
        scale: 缩放比例，0 < scale <= 1。
        min_frames, max_frames: 最终帧数上下界。
        smart_sampling: 是否启用单阶段智能采样（门控）。
        two_stage: 是否启用两阶段智能采样（粗位姿 + 视差加权）。
        poses_output_dir: 预留参数（当前未使用，仅为 API 兼容）。
        optical_flow_method: 'farneback' 或 'lk'。
        feature_type: 'orb' / 'sift' / 'rootsift'，用于两阶段粗位姿估计。

    返回：
        保存的帧图像绝对路径列表。
    """
    strategy = "two_stage" if two_stage else ("smart" if smart_sampling else "uniform")
    logger.info(
        "extract_frames 开始: strategy=%s, video=%s, output_dir=%s, "
        "fps=%.2f, scale=%.2f, frames=[%d, %d], flow=%s, feature=%s",
        strategy, video_path, output_dir,
        fps, scale, min_frames, max_frames,
        optical_flow_method, feature_type,
    )

    if two_stage:
        result = _two_stage_extract(
            video_path, output_dir, fps, scale,
            min_frames, max_frames,
            optical_flow_method, feature_type,
        )
    elif smart_sampling:
        result = _smart_extract(
            video_path, output_dir, fps, scale,
            min_frames, max_frames, optical_flow_method,
        )
    else:
        result = _uniform_extract(
            video_path, output_dir, fps, scale, min_frames, max_frames,
        )

    logger.info(
        "extract_frames 完成: strategy=%s, 保存 %d 帧 -> %s",
        strategy, len(result), output_dir,
    )
    return result


# ---------- 图片集输入 ----------
def _natural_sort_key(name: str):
    """自然排序键：数字段按数值比较（img2 < img10），文本段忽略大小写。"""
    parts = re.split(r"(\d+)", name)
    tagged = tuple(
        (0, int(part)) if part.isdigit() else (1, part.lower())
        for part in parts
        if part != ""
    )
    return tagged, name.lower()


def list_image_files(image_dir: str) -> List[str]:
    """列出图片文件夹（仅顶层）中支持的图片，按文件名自然排序。

    忽略隐藏文件、子目录与非图片扩展名；目录不存在时抛 FileNotFoundError。
    返回绝对路径列表。
    """
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"图片文件夹不存在: {image_dir}")
    files: List[str] = []
    with os.scandir(image_dir) as it:
        for entry in it:
            if not entry.is_file():
                continue
            if entry.name.startswith("."):
                continue
            ext = os.path.splitext(entry.name)[1].lower()
            if ext in IMAGE_EXTENSIONS:
                files.append(os.path.abspath(entry.path))
    files.sort(key=lambda p: _natural_sort_key(os.path.basename(p)))
    return files


def read_image_bgr(path: str) -> Optional[np.ndarray]:
    """读取 BGR 图像；兼容 Windows 中文 / 非 ASCII 路径（cv2.imread 不支持）。

    读取失败返回 None。
    """
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def _write_png(path: str, bgr: np.ndarray) -> bool:
    """写 PNG 文件；使用 imencode + tofile 以兼容 Windows 非 ASCII 路径。"""
    try:
        ok, buf = cv2.imencode(".png", bgr)
        if not ok:
            return False
        buf.tofile(path)
        return True
    except (OSError, cv2.error):
        return False


def _images_fingerprint(image_dir: str, files: List[str]) -> str:
    """根据相对路径 / 大小 / 修改时间计算图片集指纹，用于帧缓存失效判断。"""
    base = os.path.abspath(image_dir)
    h = hashlib.sha1()
    for f in files:
        try:
            st = os.stat(f)
        except OSError:
            continue
        rel = os.path.relpath(f, base).replace("\\", "/")
        h.update(f"{rel}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8"))
    return h.hexdigest()


def image_set_fingerprint(image_dir: str) -> str:
    """图片集指纹（文件列表 + 大小 + mtime）；目录不存在时抛 FileNotFoundError。"""
    files = list_image_files(image_dir)
    return _images_fingerprint(image_dir, files)


def prepare_image_frames(
    image_dir: str,
    output_dir: str,
    *,
    scale: float = DEFAULT_IMAGE_SCALE,
    max_frames: Optional[int] = None,
) -> List[str]:
    """把图片集整理为统一尺寸的 PNG 帧序列（frame_0000.png ...）。

    行为：
        - 仅扫描顶层目录，按文件名自然排序（frame2 排在 frame10 之前）；
        - 图片数超过 max_frames 时按顺序均匀抽取 max_frames 张；
        - 以第一张可读图片的目标尺寸为基准（应用 scale），其余不同尺寸的
          图片会被缩放（拉伸）到同一尺寸并记录警告；
        - 读取失败的图片跳过并记录日志。

    参数：
        image_dir: 输入图片文件夹。
        output_dir: 输出 PNG 帧目录（与视频抽帧一致）。
        scale: 缩放比例，0 < scale <= 1；图片集默认 1.0（保持原分辨率）。
        max_frames: 最多使用图片数；None 或 <=0 表示不限制。

    返回：
        保存的帧图像绝对路径列表。
    """
    if not (0.0 < float(scale) <= 1.0):
        raise ValueError(f"scale 必须在 (0, 1] 范围内，当前 {scale}")
    scale = float(scale)

    all_files = list_image_files(image_dir)
    if not all_files:
        raise ValueError(
            f"图片文件夹中未找到支持的图片文件（{'/'.join(e.lstrip('.') for e in IMAGE_EXTENSIONS)}）: {image_dir}"
        )

    total = len(all_files)
    if max_frames is not None and int(max_frames) > 0 and total > int(max_frames):
        sel = np.linspace(0, total - 1, int(max_frames), dtype=int)
        sel = np.unique(sel)
        selected = [all_files[int(i)] for i in sel]
        logger.info(
            "图片集: 共 %d 张，超过上限 max_frames=%d，按顺序均匀抽取 %d 张",
            total, int(max_frames), len(selected),
        )
    else:
        selected = all_files
        logger.info("图片集: 共 %d 张图片，使用全部", total)

    os.makedirs(output_dir, exist_ok=True)
    target_size: Optional[Tuple[int, int]] = None   # (w, h)
    ref_size: Tuple[int, int] = (0, 0)              # 参考原图 (w, h)
    paths: List[str] = []
    skipped = 0
    mismatched = 0

    for src in selected:
        bgr = read_image_bgr(src)
        if bgr is None:
            skipped += 1
            logger.warning("图片读取失败，已跳过: %s", src)
            continue
        h0, w0 = bgr.shape[:2]
        if target_size is None:
            ref_size = (w0, h0)
            ts = _compute_resized_size(w0, h0, scale)
            target_size = ts
            logger.info(
                "图片集: 参考尺寸 %dx%d -> 输出尺寸 %dx%d (scale=%.2f)",
                w0, h0, ts[0], ts[1], scale,
            )
        elif (w0, h0) != ref_size:
            if mismatched == 0:
                logger.warning(
                    "图片尺寸不一致: %s 为 %dx%d（参考 %dx%d），将缩放到统一尺寸",
                    os.path.basename(src), w0, h0, ref_size[0], ref_size[1],
                )
            mismatched += 1

        assert target_size is not None
        interp = (
            cv2.INTER_AREA
            if target_size[0] * target_size[1] < w0 * h0
            else cv2.INTER_LINEAR
        )
        resized = cv2.resize(bgr, target_size, interpolation=interp)
        fname = f"frame_{len(paths):04d}.png"
        fpath = os.path.join(output_dir, fname)
        if not _write_png(fpath, resized):
            logger.error("无法写入帧图像: %s", fpath)
            raise OSError(f"无法写入帧图像: {fpath}")
        paths.append(os.path.abspath(fpath))

    if not paths:
        raise ValueError(f"图片集中的图片均无法读取: {image_dir}")

    if skipped > 0 or mismatched > 0:
        logger.warning(
            "图片集整理: 跳过无法读取 %d 张，尺寸不一致并拉伸对齐 %d 张",
            skipped, mismatched,
        )
    logger.info(
        "prepare_image_frames 完成: 输入 %d 张，选取 %d 张，保存 %d 帧 -> %s",
        total, len(selected), len(paths), output_dir,
    )
    return paths


# ---------- 帧缓存元数据 ----------
def build_frame_meta(
    *,
    video_path: Optional[str] = None,
    images_dir: Optional[str] = None,
    scale: float = DEFAULT_VIDEO_SCALE,
    fps: float = 15.0,
    sampling_mode: str = "uniform",
    min_frames: int = 30,
    max_frames: int = 200,
    feature_type: str = "orb",
) -> dict:
    """构建写入 frame_meta.json 的当前输入元数据。

    images_dir 非空时按图片集模式记录；否则按视频模式记录（video_path 必需）。
    图片集额外记录 images_fingerprint / image_count，用于检测图片增删改。
    """
    if images_dir:
        files = list_image_files(images_dir)
        return {
            "input_mode": "images",
            "images_dir": os.path.abspath(images_dir),
            "images_fingerprint": _images_fingerprint(images_dir, files),
            "image_count": len(files),
            "scale": float(scale),
            "max_frames": int(max_frames),
            "feature_type": feature_type,
        }
    if not video_path:
        raise ValueError("build_frame_meta: 必须提供 video_path 或 images_dir")
    return {
        "input_mode": "video",
        "video": os.path.abspath(video_path),
        "scale": float(scale),
        "fps": float(fps),
        "sampling_mode": sampling_mode,
        "min_frames": int(min_frames),
        "max_frames": int(max_frames),
        "feature_type": feature_type,
    }


def compare_frame_meta(old_meta: dict, new_meta: dict) -> List[str]:
    """比较旧 / 新输入元数据，返回导致旧帧失效的原因列表。

    空列表表示可复用旧帧；兼容旧版仅有 video 字段的 frame_meta.json
    （缺少的字段不做比较）。
    """
    if not old_meta:
        return []
    new_mode = new_meta.get("input_mode", "video")
    old_mode = old_meta.get("input_mode")
    if old_mode is None:
        old_mode = "video" if old_meta.get("video") is not None else None
    if old_mode != new_mode:
        mode_labels = {"video": "视频文件", "images": "图片集"}
        reasons = [
            f"输入类型 {mode_labels.get(old_mode, str(old_mode))} → "
            f"{mode_labels.get(new_mode, new_mode)}"
        ]
        return reasons

    reasons: List[str] = []

    def _scalar_changed(key: str) -> bool:
        if old_meta.get(key) is None:
            return False
        return old_meta.get(key) != new_meta.get(key)

    if new_mode == "images":
        old_dir = old_meta.get("images_dir")
        if old_dir is not None and (
            os.path.abspath(str(old_dir)) != new_meta["images_dir"]
        ):
            reasons.append(
                f"图片文件夹 {os.path.basename(str(old_dir))} → "
                f"{os.path.basename(new_meta['images_dir'])}"
            )
        old_fp = old_meta.get("images_fingerprint")
        if old_fp is not None and old_fp != new_meta.get("images_fingerprint"):
            old_count = old_meta.get("image_count")
            new_count = new_meta.get("image_count")
            if old_count is not None and int(old_count) != int(new_count):
                reasons.append(f"图片集数量 {old_count} → {new_count} 张")
            else:
                reasons.append(f"图片集内容变化（{new_count} 张图片有增删改）")
        if _scalar_changed("max_frames"):
            reasons.append(
                f"max_frames {old_meta['max_frames']} → {new_meta['max_frames']}"
            )
    else:
        old_video = old_meta.get("video")
        if old_video is not None and (
            os.path.abspath(str(old_video)) != new_meta["video"]
        ):
            reasons.append(
                f"视频 {os.path.basename(str(old_video))} → "
                f"{os.path.basename(new_meta['video'])}"
            )
        if _scalar_changed("fps"):
            reasons.append(f"fps {old_meta['fps']} → {new_meta['fps']}")
        if _scalar_changed("sampling_mode"):
            reasons.append(
                f"sampling_mode {old_meta['sampling_mode']} → "
                f"{new_meta['sampling_mode']}"
            )
        if _scalar_changed("min_frames"):
            reasons.append(
                f"min_frames {old_meta['min_frames']} → {new_meta['min_frames']}"
            )
        if _scalar_changed("max_frames"):
            reasons.append(
                f"max_frames {old_meta['max_frames']} → {new_meta['max_frames']}"
            )

    old_scale = old_meta.get("scale")
    if old_scale is not None and abs(float(old_scale) - float(new_meta["scale"])) >= 1e-6:
        reasons.append(f"scale {float(old_scale):.2f} → {float(new_meta['scale']):.2f}")
    old_feature = old_meta.get("feature_type")
    if old_feature is not None and old_feature != new_meta.get("feature_type"):
        reasons.append(f"feature_type {old_feature} → {new_meta['feature_type']}")
    return reasons


# ---------- 内置 SfM 参数元数据 ----------
def build_sfm_meta(
    *,
    pose_estimator: str = "opencv",
    feature_type: str = "orb",
    use_focal_guess: bool = False,
    enable_loop: bool = True,
    enable_pgo: bool = True,
    enable_global_matching: bool = False,
    self_calibrate: bool = True,
    self_calib_iter: bool = False,
    rot_edge_weight: Optional[float] = None,
    pose_outlier_deg: Optional[float] = None,
    ba_threads: int = 1,
    feat_workers: Optional[int] = None,
    use_accel: bool = True,
    pnp_probe: bool = False,
) -> dict:
    """构建写入 sfm_meta.json 的位姿估计参数，用于参数变化时作废下游缓存。"""
    return {
        "pose_estimator": str(pose_estimator),
        "feature_type": str(feature_type),
        "use_focal_guess": bool(use_focal_guess),
        "enable_loop": bool(enable_loop),
        "enable_pgo": bool(enable_pgo),
        "enable_global_matching": bool(enable_global_matching),
        "self_calibrate": bool(self_calibrate),
        "self_calib_iter": bool(self_calib_iter),
        "rot_edge_weight": None if rot_edge_weight is None else float(rot_edge_weight),
        "pose_outlier_deg": None if pose_outlier_deg is None else float(pose_outlier_deg),
        "ba_threads": int(ba_threads),
        "feat_workers": None if feat_workers is None else int(feat_workers),
        "use_accel": bool(use_accel),
        "pnp_probe": bool(pnp_probe),
    }


def compare_sfm_meta(old_meta: Optional[dict], new_meta: dict) -> List[str]:
    """比较位姿估计参数；旧文件缺少的键忽略，空旧元数据视为首次写入。"""
    if not old_meta:
        return []
    reasons: List[str] = []
    for key, new_val in new_meta.items():
        if key not in old_meta:
            continue
        old_val = old_meta.get(key)
        if old_val != new_val:
            reasons.append(f"{key} {old_val} → {new_val}")
    return reasons


# ---------- 均匀采样 ----------
def _uniform_extract(
    video_path: str,
    output_dir: str,
    fps: float,
    scale: float,
    min_frames: int,
    max_frames: int,
) -> List[str]:
    """均匀采样：在时间轴上等间隔抽取目标数量的帧。"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error("无法打开视频: %s", video_path)
        raise FileNotFoundError(f"无法打开视频: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w, h = _compute_resized_size(
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            scale,
        )
        num_frames = _target_frame_count(total, orig_fps, fps, min_frames, max_frames)
        indices = np.linspace(0, total - 1, num_frames, dtype=int)

        logger.info(
            "均匀采样: 总帧数=%d, 原始FPS=%.2f, 目标FPS=%.2f, 输出尺寸=%dx%d, 目标帧数=%d",
            total, orig_fps, fps, w, h, num_frames,
        )
        logger.info(
            "均匀采样索引范围: 首=%d, 末=%d, 去重后=%d",
            int(indices[0]), int(indices[-1]), int(np.unique(indices).size),
        )

        os.makedirs(output_dir, exist_ok=True)
        paths, _ = _extract_indices(cap, indices, output_dir, w, h)
        logger.info("均匀采样完成: 计划 %d 帧, 实际保存 %d 帧", num_frames, len(paths))
        return paths
    finally:
        cap.release()


# ---------- 单阶段智能采样 ----------
def _smart_extract(
    video_path: str,
    output_dir: str,
    fps: float,
    scale: float,
    min_frames: int,
    max_frames: int,
    flow_method: str,
) -> List[str]:
    """单阶段智能采样：清晰度 + 光流门控，通过门控的帧按时间分层选择。"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error("无法打开视频: %s", video_path)
        raise FileNotFoundError(f"无法打开视频: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w, h = _compute_resized_size(
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            scale,
        )
        logger.info(
            "单阶段智能采样: 总帧数=%d, 原始FPS=%.2f, 目标FPS=%.2f, 输出尺寸=%dx%d, flow=%s",
            total, orig_fps, fps, w, h, flow_method,
        )
        return _smart_extract_from_cap(
            cap, output_dir, total, orig_fps, fps,
            min_frames, max_frames, w, h, flow_method,
        )
    finally:
        cap.release()


def _smart_extract_from_cap(
    cap: cv2.VideoCapture,
    output_dir: str,
    total: int,
    orig_fps: float,
    fps: float,
    min_frames: int,
    max_frames: int,
    w: int,
    h: int,
    flow_method: str,
) -> List[str]:
    """在已打开的 cap 上执行单阶段智能采样。

    步骤：
    1. 在约 MAX_SCORE_SAMPLES 个采样帧上计算清晰度和光流；
    2. 插值扩展到每一帧；
    3. 门控：剔除清晰度或光流低于阈值的帧；
    4. 时间覆盖兜底：每个时间分箱尽量补足到 min_per_bin 个通过帧；
    5. 时间分层选择：每段均分名额，段内按权重确定性选择；
    6. 通过帧数不足时回退到均匀采样。
    """
    sample_indices = _make_sample_indices(total)
    logger.info("打分采样点: %d 个（上限 %d），首=%d, 末=%d",
                len(sample_indices), MAX_SCORE_SAMPLES,
                int(sample_indices[0]) if len(sample_indices) else -1,
                int(sample_indices[-1]) if len(sample_indices) else -1)

    sharpness, flow = _compute_gating_scores(cap, sample_indices, flow_method)
    sharp_full = _interp_to_full(sample_indices, sharpness, total)
    flow_full = _interp_to_full(sample_indices, flow, total)

    num_frames = _target_frame_count(total, orig_fps, fps, min_frames, max_frames)
    valid = _gating_mask(sharp_full, flow_full)
    n_gated = int(valid.sum())
    valid = _enforce_time_coverage(valid, sharp_full, flow_full, total)
    n_valid = int(valid.sum())

    logger.info(
        "门控结果: 通过=%d/%d (%.1f%%), 时间覆盖兜底后=%d (%.1f%%), 目标帧数=%d",
        n_gated, total, 100.0 * n_gated / max(1, total),
        n_valid, 100.0 * n_valid / max(1, total),
        num_frames,
    )

    if n_valid < min_frames:
        # 有效帧不足 min_frames：回退到均匀采样保证帧数
        logger.warning(
            "通过门控的有效帧 %d < min_frames %d，回退到均匀采样。",
            n_valid, min_frames,
        )
        indices = np.linspace(0, total - 1, num_frames, dtype=int)
    else:
        target = min(num_frames, n_valid)
        weights = valid.astype(np.float64)
        # 单阶段无视差，权重全为 1，但依然走时间分层，保证时间均匀
        indices = _stratified_select(weights, valid, target, n_bins=SELECT_BINS)
        logger.info("时间分层选择: n_bins=%d, 目标=%d, 实际选中=%d",
                    SELECT_BINS, target, len(indices))

    os.makedirs(output_dir, exist_ok=True)
    paths, _ = _extract_indices(cap, indices, output_dir, w, h)
    logger.info("单阶段智能采样完成: 计划 %d 帧, 实际保存 %d 帧", len(indices), len(paths))
    return paths


# ---------- 两阶段智能采样 ----------
def _two_stage_extract(
    video_path: str,
    output_dir: str,
    fps: float,
    scale: float,
    min_frames: int,
    max_frames: int,
    flow_method: str,
    feature_type: str,
) -> List[str]:
    """两阶段智能采样。

    阶段 1：均匀抽取 COARSE_FRAMES 帧，估计粗略相机位姿。
    阶段 2：在采样帧上计算清晰度/光流并插值到全部帧，结合粗位姿计算视差；
            清晰度 + 光流门控、视差加权、时间分层选择最终帧。
    粗提取不足 2 帧或粗位姿估计失败时回退单阶段。
    """
    from poses import estimate_poses  # 延迟导入，避免无两阶段需求时的依赖

    logger.info("两阶段智能采样: 开始, video=%s, feature=%s, flow=%s",
                video_path, feature_type, flow_method)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error("无法打开视频: %s", video_path)
        raise FileNotFoundError(f"无法打开视频: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = _compute_resized_size(
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        scale,
    )

    logger.info(
        "两阶段: 总帧数=%d, 原始FPS=%.2f, 目标FPS=%.2f, 输出尺寸=%dx%d",
        total, orig_fps, fps, w, h,
    )

    coarse_dir = tempfile.mkdtemp(prefix="coarse_")
    logger.info("粗提取临时目录: %s", coarse_dir)

    try:
        # ---------- 阶段 1：粗提取 + 粗位姿 ----------
        coarse_raw = np.linspace(0, total - 1, min(COARSE_FRAMES, total), dtype=int)
        coarse_paths, coarse_indices = _extract_indices(cap, coarse_raw, coarse_dir, w, h)
        logger.info("阶段 1: 粗提取 %d 帧（计划 %d 帧）",
                    len(coarse_paths), len(coarse_raw))

        if len(coarse_paths) < 2:
            logger.warning("粗提取帧数不足（%d < 2），回退到单阶段智能采样。",
                           len(coarse_paths))
            return _smart_extract_from_cap(
                cap, output_dir, total, orig_fps, fps,
                min_frames, max_frames, w, h, flow_method,
            )

        try:
            # 粗位姿只为视差加权用，禁掉回环/PGO：
            #      40 帧短片无意义回环，且开销不小
            _, coarse_poses, _ = estimate_poses(
                coarse_paths, min_inliers=10, feature_type=feature_type,
                enable_loop=False, enable_pgo=False,
            )
        except Exception as e:
            logger.warning("粗位姿估计失败: %s。回退到单阶段智能采样。", e)
            return _smart_extract_from_cap(
                cap, output_dir, total, orig_fps, fps,
                min_frames, max_frames, w, h, flow_method,
            )

        n_pose_ok = sum(1 for p in coarse_poses if p is not None)
        logger.info("阶段 1: 粗位姿估计成功 %d/%d 帧",
                    n_pose_ok, len(coarse_poses))

        # ---------- 阶段 2：打分 + 门控 + 视差加权 + 分层选择 ----------
        sample_indices = _make_sample_indices(total)
        logger.info("阶段 2: 打分采样点 %d 个", len(sample_indices))

        sharpness, flow = _compute_gating_scores(cap, sample_indices, flow_method)
        sharp_full = _interp_to_full(sample_indices, sharpness, total)
        flow_full = _interp_to_full(sample_indices, flow, total)
        parallax_full = _compute_parallax_scores(total, coarse_indices, coarse_poses)

        num_frames = _target_frame_count(total, orig_fps, fps, min_frames, max_frames)
        valid = _gating_mask(sharp_full, flow_full)
        n_gated = int(valid.sum())
        valid = _enforce_time_coverage(valid, sharp_full, flow_full, total)
        n_valid = int(valid.sum())

        logger.info(
            "阶段 2: 门控通过=%d/%d (%.1f%%), 时间覆盖兜底后=%d (%.1f%%), 目标帧数=%d",
            n_gated, total, 100.0 * n_gated / max(1, total),
            n_valid, 100.0 * n_valid / max(1, total),
            num_frames,
        )

        if n_valid < min_frames:
            logger.warning(
                "通过门控的有效帧 %d < min_frames %d，回退到均匀采样。",
                n_valid, min_frames,
            )
            indices = np.linspace(0, total - 1, num_frames, dtype=int)
        else:
            # 视差加权：白墙等低视差帧保留 0.3 基础权重（另 0.7 按视差加权）
            weights = (0.3 + 0.7 * parallax_full) * valid
            if weights.sum() <= 1e-9:
                logger.warning("视差权重全为 0，退化为均匀权重。")
                weights = valid.astype(np.float64)
            target = min(num_frames, n_valid)
            indices = _stratified_select(weights, valid, target, n_bins=SELECT_BINS)
            logger.info("阶段 2: 分层选择 n_bins=%d, 目标=%d, 实际选中=%d",
                        SELECT_BINS, target, len(indices))

        os.makedirs(output_dir, exist_ok=True)
        paths, _ = _extract_indices(cap, indices, output_dir, w, h)
        logger.info("两阶段智能采样完成: 计划 %d 帧, 实际保存 %d 帧",
                    len(indices), len(paths))
        return paths
    finally:
        cap.release()
        shutil.rmtree(coarse_dir, ignore_errors=True)
        logger.info("已清理粗提取临时目录: %s", coarse_dir)


# ---------- 时间分层选择 ----------
def _stratified_select(
    weights: np.ndarray,
    valid: np.ndarray,
    num_frames: int,
    n_bins: int = SELECT_BINS,
) -> np.ndarray:
    """按时间分层选择帧。

    把时间轴均分为 n_bins 段，名额平均分配到每段（每段约 num_frames/n_bins），
    段内按 weights 确定性选择。保证即使某段权重很低（白墙、静止），
    也能分到一定名额，不会被全局按权重选择时完全跳过。

    参数：
        weights: 长度等于总帧数的权重数组，非有效帧权重会被置 0。
        valid: 长度等于总帧数的布尔掩码，标出可选的帧。
        num_frames: 目标选择帧数。
        n_bins: 时间分层段数；超过 num_frames 会被夹到 num_frames。

    返回：
        排序后的选中帧索引数组。
    """
    n = len(weights)
    if n == 0 or num_frames <= 0:
        logger.info("分层选择跳过: n=%d, num_frames=%d", n, num_frames)
        return np.array([], dtype=int)
    num_frames = min(num_frames, int(valid.sum()))
    if num_frames <= 0:
        logger.info("分层选择跳过: 有效帧为 0")
        return np.array([], dtype=int)

    # 段数不能超过目标帧数，否则每段名额不足，会有大量空段
    n_bins = max(1, min(n_bins, num_frames))

    edges = np.linspace(0, n, n_bins + 1, dtype=int)
    per_bin = num_frames // n_bins
    extra = num_frames % n_bins

    selected: List[int] = []
    empty_bins = 0
    zero_weight_bins = 0
    for b in range(n_bins):
        lo, hi = int(edges[b]), int(edges[b + 1])
        if hi <= lo:
            continue
        k = per_bin + (1 if b < extra else 0)
        k = min(k, hi - lo)
        if k <= 0:
            continue

        seg_valid = valid[lo:hi]
        if not seg_valid.any():
            # 该段无有效帧
            empty_bins += 1
            continue

        seg_w = weights[lo:hi].copy()
        seg_w[~seg_valid] = 0.0

        if seg_w.sum() <= 1e-9:
            # 段内权重全 0 但存在有效帧：段内均匀取 k 个
            zero_weight_bins += 1
            valid_local = np.where(seg_valid)[0]
            take = min(k, len(valid_local))
            idx_local = np.linspace(0, len(valid_local) - 1, take).astype(int)
            seg_indices = valid_local[idx_local]
        else:
            seg_indices = _deterministic_select(seg_w, k)

        selected.extend((seg_indices + lo).tolist())

    result = np.asarray(sorted(set(selected)), dtype=int)
    logger.info(
        "分层选择: n_bins=%d, 目标=%d, 选中=%d, 空段=%d, 零权重段=%d",
        n_bins, num_frames, len(result), empty_bins, zero_weight_bins,
    )
    return result


# ---------- 打分：清晰度 + 光流 ----------
def _compute_gating_scores(
    cap: cv2.VideoCapture,
    indices: np.ndarray,
    flow_method: str,
    score_max_side: int = SCORE_MAX_SIDE,
) -> Tuple[np.ndarray, np.ndarray]:
    """一次遍历同时计算每个采样帧的清晰度和光流分数。

    清晰度：拉普拉斯方差，反映模糊程度与内容量。
    光流：与前一采样帧的平均位移幅度除以采样间隔（归一化到"每帧"量级），
          反映帧间真实变化，剔除相机静止或重复帧。

    打分前若最大边长超过 score_max_side，则等比缩小到最大边长 = score_max_side
    （小图不放大），避免分辨率主导分数尺度。

    返回：
        sharpness: 长度等于 indices
        flow: 长度等于 indices；第一帧无前驱，用第二帧的值填充。
    """
    n = len(indices)
    sharpness = np.zeros(n, dtype=np.float64)
    flow = np.zeros(n, dtype=np.float64)
    if n == 0:
        logger.info("打分跳过: 采样点为空")
        return sharpness, flow

    method = flow_method.lower()
    prev_gray = None
    prev_idx = None
    read_fail = 0

    for i, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if not ok:
            read_fail += 1
            logger.info("打分读取失败: 帧索引=%d", int(idx))
            prev_gray = None
            prev_idx = None
            continue

        # 最大边长超过 score_max_side 时等比缩小到该边长（小图不放大），
        # 保证不同视频之间分数尺度可比
        h0, w0 = bgr.shape[:2]
        s = score_max_side / max(h0, w0)
        if s < 1.0:
            bgr = cv2.resize(
                bgr,
                (max(2, int(w0 * s)), max(2, int(h0 * s))),
                interpolation=cv2.INTER_AREA,
            )
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        sharpness[i] = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if prev_gray is not None:
            if method == "lk":
                mag = _lk_flow_magnitude(prev_gray, gray)
            else:
                f = cv2.calcOpticalFlowFarneback(
                    prev_gray, gray, None, **FARNEBACK_PARAMS,
                )
                mag = float(np.mean(np.sqrt(f[..., 0] ** 2 + f[..., 1] ** 2)))
            gap = max(1, int(idx) - int(prev_idx)) if prev_idx is not None else 1
            flow[i] = mag / gap
        prev_gray = gray
        prev_idx = int(idx)

    # 第一帧无前驱：用第二帧填充
    if n >= 2 and flow[0] == 0.0 and flow[1] > 0.0:
        flow[0] = flow[1]

    logger.info(
        "打分完成: 采样=%d, 读取失败=%d, 清晰度[中位=%.3f, 最大=%.3f], "
        "光流[中位=%.4f, 最大=%.4f]",
        n, read_fail,
        float(np.median(sharpness)), float(sharpness.max()) if n else 0.0,
        float(np.median(flow)), float(flow.max()) if n else 0.0,
    )
    return sharpness, flow


def _gating_mask(sharp_full: np.ndarray, flow_full: np.ndarray) -> np.ndarray:
    """根据清晰度和光流计算门控掩码。

    阈值 = max(分位数, 中位数 × 比例)。相对阈值随视频自身分数尺度自适应，
    避免低纹理/低分辨率视频误杀。
    """
    sharp_q = float(np.quantile(sharp_full, SHARPNESS_QUANTILE))
    flow_q = float(np.quantile(flow_full, FLOW_QUANTILE))
    sharp_med = float(np.median(sharp_full))
    flow_med = float(np.median(flow_full))

    sharp_thresh = max(sharp_q, SHARPNESS_MEDIAN_RATIO * sharp_med)
    flow_thresh = max(flow_q, FLOW_MEDIAN_RATIO * flow_med)
    mask = (sharp_full >= sharp_thresh) & (flow_full >= flow_thresh)

    logger.info(
        "门控阈值: sharpness>=%.4f (q=%.4f, med=%.4f), "
        "flow>=%.4f (q=%.4f, med=%.4f)",
        sharp_thresh, sharp_q, sharp_med,
        flow_thresh, flow_q, flow_med,
    )
    return mask


def _enforce_time_coverage(
    valid: np.ndarray,
    sharp_full: np.ndarray,
    flow_full: np.ndarray,
    total: int,
    n_bins: int = TIME_COVERAGE_BINS,
    min_per_bin: int = TIME_COVERAGE_MIN_PER_BIN,
) -> np.ndarray:
    """时间覆盖兜底：每个时间分箱尽量补足到 min_per_bin 个通过帧
    （分箱本身不足时取全箱）。

    若视频某段整体平淡（相机静止、纹理少），门控可能一帧都不通过，
    导致最终选帧挤在其他段、视角分布不均。这里对通过帧不足的段，
    按 清晰度 × 光流 补足若干帧。返回新掩码，不修改入参。
    """
    valid = valid.copy()
    if total <= 0:
        return valid
    edges = np.linspace(0, total, n_bins + 1, dtype=int)
    touched = 0
    for b in range(n_bins):
        lo, hi = int(edges[b]), int(edges[b + 1])
        if hi <= lo:
            continue
        if int(valid[lo:hi].sum()) >= min_per_bin:
            continue
        seg_score = sharp_full[lo:hi] * flow_full[lo:hi]
        k = min(min_per_bin, hi - lo)
        top = np.argsort(seg_score)[-k:] + lo
        valid[top] = True
        touched += 1

    if touched > 0:
        logger.info("时间覆盖兜底: 共补足 %d 个分箱（每箱至少 %d 帧）",
                    touched, min_per_bin)
    else:
        logger.info("时间覆盖兜底: 无需补足")
    return valid


def _lk_flow_magnitude(prev: np.ndarray, curr: np.ndarray) -> float:
    """Lucas-Kanade 稀疏光流：在网格点上计算平均位移幅度。"""
    h, w = prev.shape
    step = 16
    y_coords = np.arange(0, h, step, dtype=np.float32)
    x_coords = np.arange(0, w, step, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(x_coords, y_coords)
    pts = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 1, 2).astype(np.float32)

    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev, curr, pts, None,
        winSize=LK_WINDOW_SIZE, maxLevel=LK_MAX_LEVEL, criteria=LK_CRITERIA,
    )
    if status is None:
        logger.info("LK 光流: status 为 None，返回 0")
        return 0.0
    valid = status.ravel() == 1
    if not valid.any():
        logger.info("LK 光流: 无有效跟踪点，返回 0")
        return 0.0
    disp = (next_pts[valid] - pts[valid]).reshape(-1, 2)
    return float(np.mean(np.sqrt(np.sum(disp ** 2, axis=1))))


# ---------- 视差打分 ----------
def _compute_parallax_scores(
    total: int,
    coarse_indices: np.ndarray,
    coarse_poses: List,
) -> np.ndarray:
    """基于粗位姿的相邻基线计算每帧视差分数。

    相邻有效粗帧的基线长度 + 0.1×旋转角（弧度）作为视差代理：基线越大越值得保留。
    用 np.interp 把粗帧位置的分数插值到全部帧，再高斯平滑（sigma=2.0）并归一化
    使最大值为 1（全 0 时保持不变）。
    """
    valid_pairs = [(i, p) for i, p in enumerate(coarse_poses) if p is not None]
    if len(valid_pairs) < 2:
        logger.warning("有效粗位姿不足（%d < 2），视差分数置零。", len(valid_pairs))
        return np.zeros(total, dtype=np.float64)

    coarse_scores = np.zeros(len(coarse_indices), dtype=np.float64)
    for k in range(1, len(valid_pairs)):
        i1, p1 = valid_pairs[k - 1]
        i2, p2 = valid_pairs[k]
        t1 = np.asarray(p1.t).flatten()
        t2 = np.asarray(p2.t).flatten()
        baseline = float(np.linalg.norm(t2 - t1))
        R_rel = np.asarray(p2.R) @ np.asarray(p1.R).T
        angle = _rotation_angle(R_rel)
        coarse_scores[i2] = baseline + 0.1 * np.radians(angle)

    parallax = np.interp(np.arange(total), coarse_indices, coarse_scores)
    parallax = _gaussian_smooth(parallax, sigma=2.0)
    if parallax.max() > 1e-9:
        parallax = parallax / parallax.max()

    logger.info(
        "视差分数: 有效位姿对=%d, 归一化后[中位=%.4f, 最大=%.4f]",
        len(valid_pairs) - 1,
        float(np.median(parallax)), float(parallax.max()) if parallax.size else 0.0,
    )
    return parallax


def _rotation_angle(R: np.ndarray) -> float:
    """从旋转矩阵提取旋转角（弧度）。"""
    rv, _ = cv2.Rodrigues(R)
    return float(np.linalg.norm(rv))


# ---------- 采样与分配辅助 ----------
def _make_sample_indices(total: int) -> np.ndarray:
    """构造打分用的采样索引，目标约 MAX_SCORE_SAMPLES 个（total 较小时逐帧采样），并保证覆盖最后一帧。"""
    step = _sample_step(total)
    indices = np.arange(0, total, step, dtype=int)
    if indices.size == 0:
        indices = np.array([0], dtype=int)
    if indices[-1] != total - 1:
        indices = np.append(indices, total - 1)
    logger.info("构造采样索引: total=%d, step=%d, n=%d", total, step, len(indices))
    return indices


def _sample_step(total: int) -> int:
    """采样步长：max(1, total // MAX_SCORE_SAMPLES)；步长为 1（total 较小）时采样数接近 total。"""
    return max(1, total // MAX_SCORE_SAMPLES)


def _interp_to_full(sample_indices: np.ndarray, sample_scores: np.ndarray, total: int) -> np.ndarray:
    """把采样分数线性插值扩展到全部帧。"""
    sample_indices = np.asarray(sample_indices)
    sample_scores = np.asarray(sample_scores, dtype=np.float64)
    if sample_indices.size == 0:
        return np.zeros(total, dtype=np.float64)
    if sample_indices.size == 1:
        return np.full(total, float(sample_scores[0]), dtype=np.float64)
    return np.interp(np.arange(total), sample_indices, sample_scores)


def _gaussian_smooth(scores: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """对 1D 分数做高斯平滑，避免孤立峰值主导分配。"""
    if len(scores) < 3 or sigma <= 0:
        return scores
    size = int(4 * sigma + 1) | 1  # 保证奇数
    kernel = cv2.getGaussianKernel(size, sigma).reshape(-1)
    pad = size // 2
    padded = np.pad(scores, pad, mode="reflect")
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed[: len(scores)]


def _deterministic_select(weights: np.ndarray, num_frames: int) -> np.ndarray:
    """按权重确定性选择至多 num_frames 个不重复下标（段内使用）。

    分层采样：把累积分布 [0,1] 均分为 num_frames 段，每段取中点反查下标；
    多个目标可能映射到同一下标，去重后数量可能少于 num_frames。
    无随机数，同输入得同结果，便于复现。
    """
    n = len(weights)
    num_frames = min(num_frames, n)
    if num_frames >= n:
        return np.arange(n)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    total = w.sum()
    if total <= 0.0:
        return np.linspace(0, n - 1, num_frames, dtype=int)
    cum = np.cumsum(w) / total
    targets = (np.arange(num_frames) + 0.5) / num_frames
    indices = np.searchsorted(cum, targets)
    indices = np.clip(indices, 0, n - 1)
    return np.unique(indices)


def _target_frame_count(
    total: int,
    orig_fps: float,
    target_fps: float,
    min_frames: int,
    max_frames: int,
) -> int:
    """按目标采样率换算帧数，夹到 [min_frames, max_frames] 与 total。"""
    raw = int(total * target_fps / orig_fps)
    n = min(max(raw, min_frames), max_frames)
    result = max(1, min(n, total))
    logger.info(
        "目标帧数计算: total=%d, orig_fps=%.2f, target_fps=%.2f, "
        "raw=%d, clamp[%d, %d] -> %d",
        total, orig_fps, target_fps, raw, min_frames, max_frames, result,
    )
    return result


def _compute_resized_size(orig_w: int, orig_h: int, scale: float) -> Tuple[int, int]:
    """计算缩放后尺寸，宽高取偶数（避免后续奇数尺寸的边界问题）。"""
    w = int(orig_w * scale)
    h = int(orig_h * scale)
    if w % 2 != 0:
        w += 1
    if h % 2 != 0:
        h += 1
    result = (max(w, 2), max(h, 2))
    logger.info("缩放尺寸: %dx%d (scale=%.2f) -> %dx%d",
                orig_w, orig_h, scale, result[0], result[1])
    return result


def _extract_indices(
    cap: cv2.VideoCapture,
    indices: np.ndarray,
    output_dir: str,
    w: int,
    h: int,
) -> Tuple[List[str], np.ndarray]:
    """按给定索引抽取帧并保存为 PNG。

    返回：
        paths: 成功保存的帧路径列表（绝对路径）。
        used_indices: 与 paths 一一对应的原始帧索引；读取失败会被跳过。
    """
    paths: List[str] = []
    used: List[int] = []
    read_fail = 0
    for i, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if not ok:
            read_fail += 1
            logger.info("抽帧读取失败: 输出序号=%d, 帧索引=%d", i, int(idx))
            continue
        resized = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
        fname = f"frame_{i:04d}.png"
        fpath = os.path.join(output_dir, fname)
        if not cv2.imwrite(fpath, resized):
            logger.error("无法写入帧图像: %s", fpath)
            raise OSError(f"无法写入帧图像: {fpath}")
        paths.append(os.path.abspath(fpath))
        used.append(int(idx))

    if read_fail > 0:
        logger.warning("抽帧: 请求 %d 帧, 读取失败 %d 帧, 成功 %d 帧",
                       len(indices), read_fail, len(paths))
    else:
        logger.info("抽帧: 请求 %d 帧, 全部成功", len(indices))
    return paths, np.asarray(used, dtype=int)
