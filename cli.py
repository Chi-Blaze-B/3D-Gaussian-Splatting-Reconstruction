"""视频 / 图片集转 3D 高斯泼溅 CLI 端。"""

import argparse
import json
import logging
import os
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import psutil
import torch

import cv2

from frames import (
    extract_frames,
    prepare_image_frames,
    list_image_files,
    read_image_bgr,
    build_frame_meta,
    compare_frame_meta,
    build_sfm_meta,
    compare_sfm_meta,
    DEFAULT_VIDEO_SCALE,
    DEFAULT_IMAGE_SCALE,
)
from poses import estimate_poses, CameraPose, FrameStatus
from point_cloud import initialize_gaussians, sample_point_colors
import nvrtc_tile_rasterizer
import pytorch_pixel_rasterizer
from frame_cache import LazyFrames
from exporter import export_training_checkpoint

logger = logging.getLogger(__name__)


def format_duration(seconds: float) -> str:
    """把秒数格式化为 小时/分钟/秒 文本，短时长保留一位小数。"""
    seconds = max(0.0, float(seconds))
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}小时{minutes:02d}分{secs:02d}秒"
    if minutes > 0:
        return f"{minutes}分{secs:02d}秒"
    return f"{seconds:.1f}秒"


def format_count_4(value: int) -> str:
    """每四位插入英文逗号（万进制分组），如 633347 -> 63,3347。"""
    s = str(int(value))
    sign = "-" if s.startswith("-") else ""
    digits = s.lstrip("-")
    parts = []
    while len(digits) > 4:
        parts.insert(0, digits[-4:])
        digits = digits[:-4]
    if digits:
        parts.insert(0, digits)
    return sign + ",".join(parts)


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def set_affinity_to_all_cores() -> None:
    try:
        p = psutil.Process(os.getpid())
        all_cpus = list(range(psutil.cpu_count()))
        p.cpu_affinity(all_cpus)
        logger.info("CPU 亲和性设置为 %d 个核心", len(all_cpus))
    except Exception as e:
        logger.warning("无法设置 CPU 亲和性: %s", e)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Video / Image-Set to 3D Gaussian Splatting Pipeline (simplified)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 输入 / 输出
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--video", type=str, default=None,
        help="输入视频文件路径（与 --images 二选一）",
    )
    input_group.add_argument(
        "--images", type=str, default=None, metavar="DIR",
        help="输入图片集文件夹路径（与 --video 二选一；仅扫描顶层目录，"
             "按文件名自然排序读取 jpg/jpeg/png/bmp/tif/tiff/webp）",
    )
    parser.add_argument("--output", type=str, default="output.ply", help="输出 PLY 文件路径")
    parser.add_argument("--workdir", type=str, default="./workdir", help="中间文件工作目录")

    # 帧提取（图片集模式下仅 --scale / --max-frames 生效）
    parser.add_argument(
        "--sampling-mode", type=str,
        choices=["uniform", "smart", "two-stage"], default="uniform",
        help="帧采样策略（仅视频输入生效）：uniform / smart（光流）/ two-stage（视差+光流+纹理）",
    )
    parser.add_argument("--fps", type=float, default=15.0, help="目标帧率（仅视频输入生效）")
    parser.add_argument(
        "--scale", type=float, default=None,
        help=f"画面缩放系数 (0<scale<=1)；默认视频 {DEFAULT_VIDEO_SCALE}，"
             f"图片集 {DEFAULT_IMAGE_SCALE:g}（保持原分辨率）",
    )
    parser.add_argument("--min-frames", type=int, default=30, help="最少提取帧数（仅视频输入生效）")
    parser.add_argument(
        "--max-frames", type=int, default=200,
        help="最多帧数（图片集：图片数超过该值时按顺序均匀抽取）",
    )

    # 位姿估计
    parser.add_argument(
        "--pose-estimator", type=str,
        choices=["opencv", "colmap"], default="opencv",
        help="相机位姿估计后端（opencv=内置增量式 SfM（ORB/SIFT，另含实验性 RootSIFT），colmap=外部 COLMAP）",
    )
    parser.add_argument(
        "--feature-type", type=str,
        choices=["orb", "sift", "rootsift"], default="orb",
        help="内置 SfM 的特征描述子（orb=快速二进制，sift=鲁棒浮点，"
             "rootsift=RootSIFT 归一化 SIFT，实验性选项，暂不推荐使用）",
    )
    parser.add_argument(
        "--use-focal-guess", action="store_true",
        help="以 1.0×图像长边作为初始像素焦距（约 53° 长边方向 FOV）传给位姿估计器；"
            "仅在 --pose-estimator opencv 时生效",
    )
    # 回环 / PGO 与新 SfM 参数
    parser.add_argument(
        "--no-loop", action="store_true",
        help="关闭回环检测（短序列 / 纯前向拍摄可关，加速且减少误回环风险）",
    )
    parser.add_argument(
        "--no-pgo", action="store_true",
        help="关闭位姿图优化（无回环时收益有限）",
    )
    parser.add_argument(
        "--global-matching", action="store_true",
        help="启用全局匹配扩展（需要回环检测开启；仅内置 SfM 生效）",
    )
    parser.add_argument(
        "--no-self-calibrate", action="store_true",
        help="关闭无标定输入时的径向畸变 k1 自标定（默认开启；关闭可避免第二遍重建）",
    )
    parser.add_argument(
        "--self-calib-iter", action="store_true",
        help="自标定第二遍后再估计残余 k1，必要时跑第三遍（默认关闭，耗时增加）",
    )
    parser.add_argument(
        "--rot-edge-weight", type=float, default=None,
        help="两视图旋转一致性边权重（默认 100；0 关闭；仅内置 SfM 生效）",
    )
    parser.add_argument(
        "--pose-outlier-deg", type=float, default=None,
        help="位姿离群检测角度阈值（默认 12°；0 关闭；仅内置 SfM 生效）",
    )
    parser.add_argument(
        "--ba-threads", type=int, default=1,
        help="BA（pyceres）线程数（默认 1；仅内置 SfM 生效）",
    )
    parser.add_argument(
        "--feat-workers", type=int, default=None,
        help="特征提取并行进程数（默认自动；仅内置 SfM 生效）",
    )
    parser.add_argument(
        "--no-accel", action="store_true",
        help="关闭 SfM 的 Cython 加速内核（回退纯 Python，结果一致但较慢）",
    )
    parser.add_argument(
        "--pnp-probe", action="store_true",
        help="开启 PnP 失败帧只读诊断探针（不改变重建产物）",
    )

    # 训练
    parser.add_argument("--num-epochs", type=int, default=3000, help="训练轮数")
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "cpu", "cuda"],
        help="运行设备",
    )
    parser.add_argument(
        "--max-gaussians", type=int, default=None,
        help="高斯数量上限；不指定则按可用显存与帧分辨率自动计算（可用 --show-config 查看，查看时仍需提供 --video/--images 占位参数）",
    )
    parser.add_argument("--eval-every", type=int, default=500, help="每 N 轮打印一次损失（首轮/续训首轮也会打印）")

    # 高级特性
    parser.add_argument(
        "--sh-degree", type=int, default=0, choices=[0, 1, 2, 3],
        help="球谐阶数（0=仅漫反射，3=完整视角相关）",
    )
    parser.add_argument("--sh-warmup-steps", type=int, default=200,
                        help="球谐阶数渐进提升的步数")
    parser.add_argument("--ssim-warmup-steps", type=int, default=500,
                        help="SSIM 权重线性提升的步数（从 0 升到 --ssim-weight-max，默认 0.2）")
    parser.add_argument("--ssim-weight-max", type=float, default=0.2,
                        help="预热后 SSIM 权重上限")
    parser.add_argument("--random-background", action="store_true",
                        help="训练时随机使用黑/白背景")
    parser.add_argument("--train-focal", action="store_true",
                        help="训练时学习焦距（自标定）")
    parser.add_argument("--amp", action="store_true",
                        help="混合精度训练（仅 CUDA 设备生效；fp16，带 Tensor Core 的 NVIDIA 显卡有收益，光栅化器保持 fp32）")

    # 断点续训
    parser.add_argument("--resume-dir", type=str, default=None,
                        help="使用指定 workdir 续训；仍需提供 --video/--images；存在 training_state.pt 时恢复训练进度，否则从头训练")

    # 信息输出
    parser.add_argument("--show-config", action="store_true",
                        help="按 --device 与输入分辨率打印硬件自适应渲染配置后退出（输入路径不存在时按 1920x1080 参考估算；仍需同时提供 --video 或 --images 占位参数）")

    return parser


def load_poses(poses_data: np.ndarray) -> list:
    """从定长 [n,4,4] 数组还原位姿列表，NaN 行表示位姿缺失。"""
    poses = []
    for p in poses_data:
        if np.isnan(p).any():
            poses.append(None)
        else:
            poses.append(CameraPose(R=p[:3, :3].copy(), t=p[:3, 3].copy()))
    return poses


def save_poses(poses: list, path: Path) -> None:
    """位姿列表保存为定长 [n,4,4] 数组，缺失位姿填 NaN。"""
    poses_arr = np.full((len(poses), 4, 4), np.nan, dtype=np.float32)
    for i, p in enumerate(poses):
        if p is not None:
            poses_arr[i] = p.RT
    np.save(path, poses_arr)


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def _scaled_frame_dims(w: int, h: int, scale: float):
    """按 frames._compute_resized_size 的规则计算偶数的缩放后尺寸。"""
    try:
        sc = float(scale)
    except (TypeError, ValueError):
        sc = 0.0
    if not (0.0 < sc <= 1.0):
        return None, None
    ww = int(w * sc)
    hh = int(h * sc)
    if ww % 2 != 0:
        ww += 1
    if hh % 2 != 0:
        hh += 1
    return max(ww, 2), max(hh, 2)


def probe_input_dims_for_show_config(args) -> tuple:
    """探测 --video / --images 应用 --scale 后的帧尺寸；失败返回 (None, None)。"""
    if args.images:
        try:
            if not os.path.isdir(args.images):
                return None, None
            files = list_image_files(args.images)
            if not files:
                return None, None
            img = None
            for fp in files:
                img = read_image_bgr(fp)
                if img is not None:
                    break
            if img is None:
                return None, None
            h, w = img.shape[:2]
        except Exception:
            return None, None
        scale = args.scale if args.scale is not None else DEFAULT_IMAGE_SCALE
        return _scaled_frame_dims(w, h, scale)
    if args.video:
        cap = None
        try:
            if not os.path.isfile(args.video):
                return None, None
            cap = cv2.VideoCapture(args.video)
            if not cap.isOpened():
                return None, None
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            if w <= 0 or h <= 0:
                return None, None
        except Exception:
            return None, None
        finally:
            if cap is not None:
                cap.release()
        scale = args.scale if args.scale is not None else DEFAULT_VIDEO_SCALE
        return _scaled_frame_dims(w, h, scale)
    return None, None


def _switch_trainer_to_pytorch(trainer, device: str, image_width: int, image_height: int):
    """NVRTC 运行期失败时由 CLI 切换 PyTorch 逐像素后端（按 PyTorch 档位重算并修剪超限高斯）。"""
    pt_cfg = pytorch_pixel_rasterizer.auto_tune_config(
        device=device, image_width=image_width, image_height=image_height)
    old_cap = int(trainer.adaptive_density.max_gaussians)
    new_cap = min(old_cap, int(pt_cfg.max_gaussians))
    if new_cap < old_cap:
        trainer.adaptive_density.max_gaussians = new_cap
        if trainer.gaussians.num_gaussians > new_cap:
            n_pr = trainer.adaptive_density.prune(enforce_cap=True)
            trainer.adaptive_density._cadence = 0
            logger.warning("[NVRTC 回退] 按 PyTorch 上限裁剪 %d 个高斯，剩余 %d 个",
                           n_pr, trainer.gaussians.num_gaussians)
    cfg = replace(pt_cfg, max_gaussians=new_cap)
    trainer.render_config = cfg
    trainer.rasterizer = pytorch_pixel_rasterizer.make_rasterizer(
        image_width, image_height, cfg)
    logger.warning(
        "[NVRTC 回退] 已切换 PyTorch 逐像素后端：raster_chunk=%d radius_max=%d max_gaussians=%s",
        cfg.raster_chunk, cfg.radius_max, format_count_4(cfg.max_gaussians))
    return cfg


def _select_backend_and_config(device: str, image_width=None, image_height=None):
    """同时引入 NVRTC / PyTorch 后端，按设备与 NVRTC 预检决定调用；NVRTC 不可用时回退 PyTorch。"""
    if str(device).startswith("cuda") and torch.cuda.is_available():
        ok, reason = nvrtc_tile_rasterizer.preflight(device)
        if ok:
            try:
                cfg = nvrtc_tile_rasterizer.auto_tune_config(
                    device=device, image_width=image_width, image_height=image_height)
                return nvrtc_tile_rasterizer, cfg
            except Exception as exc:
                reason = str(exc) or type(exc).__name__
        logger.warning("[AutoTune] NVRTC 不可用（%s），回退 PyTorch 逐像素后端", reason)
    cfg = pytorch_pixel_rasterizer.auto_tune_config(
        device=device, image_width=image_width, image_height=image_height)
    return pytorch_pixel_rasterizer, cfg


def print_render_config(device: str, image_width=None, image_height=None,
                        max_gaussians=None) -> None:
    _, cfg = _select_backend_and_config(device, image_width, image_height)
    auto_max = cfg.max_gaussians
    override = int(max_gaussians) if max_gaussians is not None else None
    if override is not None and override != auto_max:
        cfg = replace(cfg, max_gaussians=override)
    if cfg.source == "cuda-nvrtc":
        if image_width and image_height:
            res_label = f"{int(image_width)}x{int(image_height)}（实际）"
        else:
            res_label = "1920x1080（参考：未探测到输入，训练时按实际帧尺寸重算）"
    else:
        res_label = "不适用（PyTorch 逐像素档位与帧分辨率无关）"
    if cfg.source == "cuda-nvrtc":
        backend_label = "NVRTC 逐瓦片"
    elif str(device).startswith("cuda"):
        backend_label = "PyTorch 逐像素"
    else:
        backend_label = "PyTorch 逐像素（CPU）"
    print("硬件自适应渲染配置：")
    print(f"  设备:          {device}")
    print(f"  光栅化后端:    {backend_label}")
    print(f"  分档来源:      {cfg.source}")
    print(f"  硬件容量:      {cfg.hardware_gb:.1f} GB")
    print(f"  帧分辨率:      {res_label}")
    if cfg.source == "cuda-nvrtc":
        print("  raster_chunk:  不适用（NVRTC 不使用分块）")
    else:
        print(f"  raster_chunk:  {cfg.raster_chunk}")
    print(f"  radius_max:    {cfg.radius_max}")
    print(f"  max_span:      {cfg.max_span}")
    max_label = format_count_4(cfg.max_gaussians)
    if override is not None and override != auto_max:
        max_label += f"（手动覆盖，自动值 {format_count_4(auto_max)}）"
    print(f"  max_gaussians: {max_label}")
    if cfg.source == "cuda-nvrtc":
        print("  （NVRTC 档位已按帧分辨率扣除固定显存开销，并同时受稠密化瞬时峰值约束）")


def _estimate_frame_mb(paths) -> float:
    """估算单帧 RGB uint8 内存占用（MB），与 LazyFrames 缓存单位对齐。"""
    try:
        img = cv2.imread(paths[0], cv2.IMREAD_COLOR)
        if img is None:
            return 6.0  # 1080p 估算
        return img.shape[0] * img.shape[1] * 3 / (1024 ** 2)
    except Exception:
        return 6.0


def _write_xyzrgb_ply(path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """写二进制 PLY（x y z + red green blue）。xyz 期望 (N,3)，rgb 期望 (N,3) uint8。"""
    xyz = np.asarray(xyz, dtype=np.float32)
    n = int(xyz.shape[0])
    if n == 0:
        return
    if rgb is None:
        rgb = np.full((n, 3), 128, dtype=np.uint8)
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.shape[0] != n:
        rgb = np.full((n, 3), 128, dtype=np.uint8)

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ])
    arr = np.empty(n, dtype=dtype)
    arr["x"] = xyz[:, 0]
    arr["y"] = xyz[:, 1]
    arr["z"] = xyz[:, 2]
    arr["r"] = rgb[:, 0]
    arr["g"] = rgb[:, 1]
    arr["b"] = rgb[:, 2]
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(arr.tobytes())


def _build_train_poses(poses, sfm_result, n_frames):
    """返回与 n_frames 对齐的位姿列表；LOST/INVALID 或 None 填 None，有效位姿转为 float32 RT。"""
    train_poses = []
    if sfm_result is not None and sfm_result.frame_status is not None:
        statuses = sfm_result.frame_status
        n_lost = 0
        for i in range(n_frames):
            p = poses[i] if i < len(poses) else None
            st = statuses[i] if i < len(statuses) else None
            if p is None or st in (FrameStatus.LOST, FrameStatus.INVALID):
                train_poses.append(None)
                n_lost += 1
            else:
                train_poses.append(p.RT.astype(np.float32))
        if n_lost > 0:
            logger.info("训练位姿过滤：跳过 %d/%d 帧（LOST / INVALID）",
                        n_lost, n_frames)
    else:
        for p in poses[:n_frames]:
            train_poses.append(p.RT.astype(np.float32) if p is not None else None)
    return train_poses


def run_pipeline(args: argparse.Namespace) -> None:
    overall_start = time.time()

    images_arg = getattr(args, "images", None)
    video_arg = getattr(args, "video", None)
    if images_arg and video_arg:
        logger.error("--video 与 --images 不能同时指定。")
        sys.exit(1)
    if images_arg:
        input_mode = "images"
    elif video_arg:
        input_mode = "video"
    else:
        logger.error("必须指定 --video 或 --images。")
        sys.exit(1)

    # --scale 默认值随输入类型变化：视频 0.5，图片集 1.0
    if args.scale is None:
        args.scale = (
            DEFAULT_IMAGE_SCALE if input_mode == "images" else DEFAULT_VIDEO_SCALE
        )
    if not (0.0 < float(args.scale) <= 1.0):
        logger.error("scale 必须在 (0, 1] 范围内: %s", args.scale)
        sys.exit(1)
    if args.max_gaussians is not None and int(args.max_gaussians) <= 0:
        logger.error("max-gaussians 必须为正整数: %s", args.max_gaussians)
        sys.exit(1)

    # --resume-dir 时 workdir 强制指向该目录
    workdir = Path(args.workdir)
    if args.resume_dir is not None:
        workdir = Path(args.resume_dir)
        if not workdir.exists():
            logger.error("续训目录不存在: %s", args.resume_dir)
            sys.exit(1)
        logger.info("从以下工作目录续训: %s", workdir)
    else:
        workdir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    logger.info("使用设备: %s", device)

    sfm_meta = build_sfm_meta(
        pose_estimator=args.pose_estimator,
        feature_type=args.feature_type,
        use_focal_guess=bool(args.use_focal_guess),
        enable_loop=not args.no_loop,
        enable_pgo=not args.no_pgo,
        enable_global_matching=bool(args.global_matching),
        self_calibrate=not args.no_self_calibrate,
        self_calib_iter=bool(args.self_calib_iter),
        rot_edge_weight=args.rot_edge_weight,
        pose_outlier_deg=args.pose_outlier_deg,
        ba_threads=args.ba_threads,
        feat_workers=args.feat_workers,
        use_accel=not args.no_accel,
        pnp_probe=bool(args.pnp_probe),
    )

    frame_dir = workdir / "frames"
    poses_dir = workdir / "poses"
    poses_dir.mkdir(exist_ok=True)

    logger.info("=" * 60)
    logger.info("  %s → 3D 高斯泼溅", "图片集" if input_mode == "images" else "视频")
    logger.info("=" * 60)

    # 步骤 1：提取帧 / 整理图片集
    logger.info(
        "[1/5] 正在%s...",
        "整理图片集帧" if input_mode == "images" else "提取帧",
    )
    t0 = time.time()

    frame_paths_file = workdir / "frame_paths.txt"
    meta_path = workdir / "frame_meta.json"

    if input_mode == "images":
        input_meta = build_frame_meta(
            images_dir=images_arg,
            scale=args.scale,
            max_frames=args.max_frames,
            feature_type=args.feature_type,
        )
    else:
        input_meta = build_frame_meta(
            video_path=video_arg,
            scale=args.scale,
            fps=args.fps,
            sampling_mode=args.sampling_mode,
            min_frames=args.min_frames,
            max_frames=args.max_frames,
            feature_type=args.feature_type,
        )

    can_reuse_frames = frame_paths_file.exists()

    # 输入参数（来源 / scale / fps / sampling_mode / 帧数范围 / feature_type 等）
    # 任一变化都会改变下游语义，需要作废所有缓存。
    if can_reuse_frames and meta_path.exists():
        try:
            old_meta = json.loads(meta_path.read_text())
        except Exception:
            old_meta = {}

        mismatch_reasons = compare_frame_meta(old_meta, input_meta)
        if mismatch_reasons:
            logger.warning(
                "  输入参数变化（%s），重新准备帧并作废下游缓存（位姿 / 高斯 / 检查点）",
                "; ".join(mismatch_reasons),
            )
            can_reuse_frames = False
            for stale in (
                workdir / "training_state.pt",
                workdir / "best_training_state.pt",
                workdir / "gaussian_params.npz",
                workdir / "intrinsics.npy",
                workdir / "poses.npy",
                workdir / "sparse_points.npy",
                workdir / "sparse_points.ply",
            ):
                try:
                    if stale.exists():
                        stale.unlink()
                        logger.info("  🗑  已删除过期文件 %s", stale.name)
                except OSError as e:
                    logger.warning("  ⚠️  无法删除过期文件 %s: %s", stale.name, e)
    elif can_reuse_frames:
        logger.info("  提示: 复用旧帧（无 frame_meta.json，未校验提取参数）")

    if can_reuse_frames:
        frame_paths = [p.strip() for p in frame_paths_file.read_text().splitlines()]
        logger.info("已从 %s 加载 %d 帧", workdir, len(frame_paths))
    else:
        if input_mode == "images":
            try:
                frame_paths = prepare_image_frames(
                    image_dir=str(images_arg),
                    output_dir=str(frame_dir),
                    scale=args.scale,
                    max_frames=args.max_frames,
                )
            except (ValueError, OSError) as e:
                logger.error("图片集准备失败: %s", e)
                sys.exit(1)
            logger.info("已从图片集准备 %d 帧（耗时 %.1fs）",
                        len(frame_paths), time.time() - t0)
        else:
            smart_sampling = args.sampling_mode != "uniform"
            two_stage = args.sampling_mode == "two-stage"

            frame_paths = extract_frames(
                video_path=str(video_arg),
                output_dir=str(frame_dir),
                fps=args.fps,
                scale=args.scale,
                min_frames=args.min_frames,
                max_frames=args.max_frames,
                smart_sampling=smart_sampling,
                two_stage=two_stage,
                poses_output_dir=str(poses_dir / "coarse_poses") if two_stage else None,
                optical_flow_method="farneback",
                feature_type=args.feature_type,
            )
            logger.info("已提取 %d 帧（耗时 %.1fs）", len(frame_paths), time.time() - t0)
        frame_paths_file.write_text("\n".join(frame_paths))
        meta_path.write_text(json.dumps(input_meta))

    if len(frame_paths) < 2:
        logger.error(
            "图片集至少需要 2 张有效图片。"
            if input_mode == "images" else "至少需要 2 帧。"
        )
        sys.exit(1)

    # 位姿估计参数变化时作废位姿 / 高斯 / 检查点缓存（帧本身仍可复用）。
    sfm_meta_path = workdir / "sfm_meta.json"
    old_sfm_meta = None
    if sfm_meta_path.exists():
        try:
            old_sfm_meta = json.loads(sfm_meta_path.read_text())
        except Exception:
            old_sfm_meta = {}
    sfm_reasons = compare_sfm_meta(old_sfm_meta, sfm_meta)
    if sfm_reasons:
        logger.warning(
            "  SfM 参数变化（%s），作废下游缓存（位姿 / 高斯 / 检查点）",
            "; ".join(sfm_reasons),
        )
        for stale in (
            workdir / "intrinsics.npy",
            workdir / "poses.npy",
            workdir / "sparse_points.npy",
            workdir / "sparse_points.ply",
            workdir / "gaussian_params.npz",
            workdir / "training_state.pt",
            workdir / "best_training_state.pt",
        ):
            try:
                if stale.exists():
                    stale.unlink()
                    logger.info("  🗑  已删除过期文件 %s", stale.name)
            except OSError as e:
                logger.warning("  ⚠️  无法删除过期文件 %s: %s", stale.name, e)
    sfm_meta_path.write_text(json.dumps(sfm_meta, ensure_ascii=False))

    # ---- 帧容器：按估算内存选 preload / LRU ----
    per_frame_mb = _estimate_frame_mb(frame_paths)
    total_mb = per_frame_mb * len(frame_paths)
    if total_mb > 4096:
        # 帧缓存总量 >4GB 时限制常驻帧数；LRU 上限 128–512 随序列长度调整，避免内存超支
        cache_n = min(512, max(128, len(frame_paths) // 2))
        frames = LazyFrames(frame_paths, preload=False, cache_size=cache_n)
        logger.info("帧缓存约 %.0fMB > 4GB，启用 LRU 滑窗（%d 帧上限）",
                    total_mb, cache_n)
    else:
        frames = LazyFrames(frame_paths, preload=True)
        logger.info("帧缓存：全量预加载（约 %.0fMB）", total_mb)

    h, w = frames[0].shape[:2]
    logger.info("帧分辨率: %dx%d", w, h)

    # 步骤 2：估计相机位姿
    logger.info("[2/5] 正在估计相机位姿...")
    t0 = time.time()

    intrinsics_file = workdir / "intrinsics.npy"
    poses_file = workdir / "poses.npy"
    sparse_file = workdir / "sparse_points.npy"

    # 仅当本轮新跑 SfM 时才有值，用于后续复用 rgb / obs_per_point
    sfm_result = None

    if intrinsics_file.exists() and poses_file.exists() and sparse_file.exists():
        K = np.load(intrinsics_file)
        sparse_points = np.load(sparse_file)
        poses = load_poses(np.load(poses_file))
        logger.info("已从 %s 加载位姿", workdir)
    else:
        focal_guess = None
        if args.use_focal_guess:
            focal_guess = float(max(w, h))
            fov_deg = 2.0 * np.degrees(np.arctan(max(w, h) / (2.0 * focal_guess)))
            axis = "水平" if w >= h else "垂直"
            logger.info("初始焦距猜测: %.1fpx（约 %.0f° %s FOV）",
                        focal_guess, fov_deg, axis)

        if args.pose_estimator == "colmap":
            try:
                from colmap_poses import estimate_poses_with_colmap
                intrinsics, poses, sparse_points = estimate_poses_with_colmap(
                    frame_paths, str(workdir)
                )
                K = intrinsics.K
            except (ImportError, RuntimeError) as e:
                logger.error("COLMAP 失败: %s。请安装 COLMAP 或改用 --pose-estimator opencv。", e)
                sys.exit(1)
        else:  # opencv（内置 SfM 后端）
            try:
                logger.info(
                    "内置 SfM 配置：特征=%s，初始焦距猜测=%s，自标定=%s，回环=%s，PGO=%s，"
                    "全局匹配=%s，Cython 加速=%s",
                    args.feature_type,
                    "开" if args.use_focal_guess else "关",
                    "开" if not args.no_self_calibrate else "关",
                    "开" if not args.no_loop else "关",
                    "开" if not args.no_pgo else "关",
                    "开" if args.global_matching else "关",
                    "开" if not args.no_accel else "关",
                )
                sfm_result = estimate_poses(
                    frame_paths,
                    min_inliers=25,
                    feature_type=args.feature_type,
                    focal_guess=focal_guess,
                    aspect_ratio=1.0,
                    enable_loop=not args.no_loop,
                    enable_pgo=not args.no_pgo,
                    enable_global_matching=bool(args.global_matching),
                    self_calibrate=not args.no_self_calibrate,
                    self_calib_iter=bool(args.self_calib_iter),
                    rot_edge_weight=args.rot_edge_weight,
                    pose_outlier_deg=args.pose_outlier_deg,
                    ba_threads=args.ba_threads,
                    feat_workers=args.feat_workers,
                    use_accel=not args.no_accel,
                    pnp_probe=bool(args.pnp_probe),
                )
                K = sfm_result.intrinsics.K
                poses = sfm_result.poses
                sparse_points = sfm_result.xyz
            except (RuntimeError, ValueError, FileNotFoundError, OSError) as e:
                logger.error("位姿估算失败: %s", e)
                logger.error(
                    "建议：改用 --pose-estimator colmap，"
                    "或换用平移充分、纹理丰富、无大面积运动模糊的素材。"
                )
                sys.exit(1)

            if sfm_result.frame_status is not None:
                st = Counter(sfm_result.frame_status)
                logger.info("SfM 帧状态: %s", dict(st))
                logger.info("SfM 关键帧: %d / %d",
                            len(sfm_result.keyframes), len(frame_paths))
                logger.info("SfM 回环: %d 处", len(sfm_result.loop_closures))
                if len(sfm_result.loop_closures) > 0:
                    for a, b in sfm_result.loop_closures[:10]:
                        logger.info("  loop: %d ↔ %d", a, b)
                n_lost = st.get(FrameStatus.LOST, 0) + st.get(FrameStatus.INVALID, 0)
                if n_lost > len(frame_paths) * 0.3:
                    logger.warning(
                        "超过 30%% 的帧丢失/无效（%d / %d），"
                        "建议改用 --pose-estimator colmap 或更换素材。",
                        n_lost, len(frame_paths),
                    )

            # 导出稀疏点云，便于外部工具检查 SfM 质量
            try:
                sparse_ply = workdir / "sparse_points.ply"
                _write_xyzrgb_ply(
                    str(sparse_ply),
                    sparse_points,
                    sfm_result.rgb if sfm_result.rgb is not None else None,
                )
                logger.info("稀疏点云已导出: %s（可用 MeshLab / CloudCompare 检查位姿）",
                            sparse_ply)
            except Exception as e:
                logger.warning("稀疏点云导出失败: %s", e)

        np.save(intrinsics_file, K)
        save_poses(poses, poses_file)
        # 空点云也写盘：下游缓存判定依赖此文件存在
        if sparse_points is None:
            sparse_points = np.zeros((0, 3), dtype=np.float32)
        np.save(sparse_file, sparse_points)

    while len(poses) < len(frame_paths):
        poses.append(None)

    # 用 frame_status 判定有效位姿数，而非 poses 里是否有 None
    if sfm_result is not None and sfm_result.frame_status is not None:
        statuses = sfm_result.frame_status
        valid_count = sum(
            1 for i, p in enumerate(poses)
            if p is not None
            and i < len(statuses)
            and statuses[i] not in (FrameStatus.LOST, FrameStatus.INVALID)
        )
    else:
        valid_count = sum(1 for p in poses if p is not None)
    logger.info("共 %d 帧，其中 %d 帧位姿有效（耗时 %.1fs）",
                len(frame_paths), valid_count, time.time() - t0)

    if valid_count < 3:
        logger.error("有效位姿过少。请检查输入素材（视频/图片集）质量，或改用 --pose-estimator colmap。")
        sys.exit(1)

    # 步骤 3：初始化高斯
    logger.info("[3/5] 正在初始化 3D 高斯...")
    t0 = time.time()

    gauss_init_file = workdir / "gaussian_params.npz"
    required_keys = ("positions", "scales", "opacities", "sh_coeffs", "rotations")

    gauss_init = None
    if gauss_init_file.exists():
        try:
            params = dict(np.load(gauss_init_file))
            missing = [k for k in required_keys if k not in params]
            if missing:
                logger.warning(
                    "gaussian_params.npz 缺少键 %s，重新初始化", missing
                )
            else:
                n_loaded = int(params["positions"].shape[0])
                if n_loaded == 0:
                    # 早期版本可能写入空 npz，加载它会训练出空 PLY
                    logger.warning(
                        "gaussian_params.npz 为空（0 个高斯），删除并重新初始化"
                    )
                    try:
                        gauss_init_file.unlink()
                    except OSError as e:
                        logger.warning("删除空 npz 失败: %s", e)
                else:
                    gauss_init = {k: params[k] for k in required_keys}
                    logger.info("已从 %s 加载 %d 个初始化高斯", workdir, n_loaded)
        except Exception as e:
            logger.warning("读取 gaussian_params.npz 失败: %s，重新初始化", e)

    if gauss_init is None:
        # 本轮刚跑完 SfM 时优先复用其内建颜色 / 观测计数，省掉全量帧读取
        use_sfm_colors = (
            sfm_result is not None
            and sfm_result.rgb is not None
            and len(sfm_result.rgb) == len(sparse_points)
        )

        if use_sfm_colors:
            colors = np.asarray(sfm_result.rgb, dtype=np.uint8)
            if (sfm_result.obs_per_point is not None
                    and len(sfm_result.obs_per_point) == len(sparse_points)):
                counts = np.array([len(o) for o in sfm_result.obs_per_point], dtype=np.int32)
            else:
                counts = np.ones(len(sparse_points), dtype=np.int32)
            logger.info("复用 SfM 内建颜色（%d 点，无需重采样）", len(colors))
        else:
            class _Intrinsics:
                pass
            _intr = _Intrinsics()
            _intr.K = K
            colors, counts = sample_point_colors(sparse_points, poses, frames, _intr)
            logger.info("从帧重采样颜色（%d 点）", len(colors))

        gauss_init = initialize_gaussians(sparse_points, colors, counts)

        num_gs = int(gauss_init["positions"].shape[0])
        if num_gs == 0:
            # 0 高斯会训练出无意义的空 PLY，直接退出
            logger.error(
                "初始化高斯数为 0：sparse_points=%d，colors=%d。"
                "可能原因：SfM 未产出有效点云，或点云被全部剔除。"
                "请检查输入素材质量，或改用 --pose-estimator colmap。",
                len(sparse_points), len(colors),
            )
            sys.exit(1)

        np.savez(gauss_init_file, **gauss_init)
        logger.info("已初始化 %d 个高斯（耗时 %.1fs）",
                    num_gs, time.time() - t0)

        if sfm_result is not None and sfm_result.keyframes:
            logger.info("  SfM 关键帧: %d / %d",
                        len(sfm_result.keyframes), len(frame_paths))
    else:
        logger.info("已加载 %d 个高斯（跳过初始化）",
                    gauss_init["positions"].shape[0])

    # 步骤 4：训练
    logger.info("[4/5] 正在训练 3D 高斯...")
    if args.sh_degree > 0:
        logger.info("SH 阶数: %d，升温步数: %d", args.sh_degree, args.sh_warmup_steps)
    if args.ssim_warmup_steps > 0:
        logger.info("SSIM 升温步数: %d，最大权重: %s",
                    args.ssim_warmup_steps, args.ssim_weight_max)
    if args.random_background:
        logger.info("随机背景: 已启用")
    if args.train_focal:
        logger.info("焦距自校准: 已启用")

    # 同时引入 NVRTC / PyTorch 后端，由 CLI 按设备与 NVRTC 预检决定调用并推导参数
    backend, render_config = _select_backend_and_config(device, w, h)
    if args.max_gaussians is not None and args.max_gaussians != render_config.max_gaussians:
        old_max = render_config.max_gaussians
        render_config = replace(render_config, max_gaussians=int(args.max_gaussians))
        logger.info("max_gaussians 覆盖：%s → %s",
                    format_count_4(old_max), format_count_4(render_config.max_gaussians))

    gaussians = backend.Gaussian3D()
    gaussians.initialize_from_dict(gauss_init, device=device)

    if render_config.source == "cuda-nvrtc":
        logger.info("渲染配置（设备=%s，帧 %dx%d）：radius_max=%d max_span=%d "
                    "max_gaussians=%s (来源=%s, 硬件 %.1fGB)",
                    device, w, h, render_config.radius_max, render_config.max_span,
                    format_count_4(render_config.max_gaussians), render_config.source,
                    render_config.hardware_gb)
    else:
        logger.info("渲染配置（设备=%s，帧 %dx%d）：raster_chunk=%d radius_max=%d max_span=%d "
                    "max_gaussians=%s (来源=%s, 硬件 %.1fGB)",
                    device, w, h, render_config.raster_chunk, render_config.radius_max,
                    render_config.max_span, format_count_4(render_config.max_gaussians),
                    render_config.source, render_config.hardware_gb)

    rasterizer = backend.make_rasterizer(w, h, render_config)
    trainer = backend.Trainer(
        gaussians=gaussians,
        K=K,
        image_width=w,
        image_height=h,
        device=device,
        rasterizer=rasterizer,
        sh_degree=args.sh_degree,
        random_background=args.random_background,
        train_focal=args.train_focal,
        render_config=render_config,
        sh_warmup_steps=args.sh_warmup_steps,
        ssim_warmup_steps=args.ssim_warmup_steps,
        ssim_weight_max=args.ssim_weight_max,
        use_amp=args.amp,
    )

    train_poses = _build_train_poses(poses, sfm_result, len(frame_paths))

    start_epoch = 1
    start_frame = 0
    pt_ckpt = workdir / "training_state.pt"
    best_loss = float("inf")
    training_start = time.time()

    if pt_ckpt.exists():
        try:
            trainer.load_training_state(str(pt_ckpt), device=device)
            best_loss = trainer.best_loss
            saved = trainer.current_step
            n_valid = sum(1 for p in train_poses if p is not None)
            start_epoch = max(1, saved // max(n_valid, 1) + 1)
            start_frame = (trainer.last_frame_index + 1) if (n_valid > 0 and saved % n_valid != 0) else 0
            if start_frame > 0:
                logger.info("已恢复：从第 %d 轮（步 %d）继续，接续帧 %d",
                            start_epoch, saved, start_frame)
            else:
                logger.info("已恢复：从第 %d 轮（步 %d）继续", start_epoch, saved)
        except Exception as e:
            logger.warning("加载训练状态失败: %s。将从头开始训练。", e)

    for epoch in range(start_epoch, args.num_epochs + 1):
        try:
            avg_loss = trainer.train_epoch(
                frames_iter=frames,
                camera_poses=train_poses,
                stop_event=None,
                progress_callback=None,
                loss_threshold=1.0,
                checkpoint_path=str(pt_ckpt),
                start_frame=start_frame,
            )
            start_frame = 0
        except backend.LossDivergenceError as e:
            logger.warning("损失发散: %s", e)
            trainer.save_training_state(str(pt_ckpt))
            break
        except KeyboardInterrupt:
            logger.info("用户中断，正在保存检查点...")
            trainer.save_training_state(str(pt_ckpt))
            logger.info("检查点已保存。可用 --resume-dir %s 续训", workdir)
            sys.exit(0)
        except Exception as e:
            if getattr(trainer.render_config, "source", "") != "cuda-nvrtc":
                raise
            logger.warning("NVRTC 训练执行失败（%s），回退 PyTorch 逐像素后端", e)
            _switch_trainer_to_pytorch(trainer, device, w, h)
            try:
                avg_loss = trainer.train_epoch(
                    frames_iter=frames,
                    camera_poses=train_poses,
                    stop_event=None,
                    progress_callback=None,
                    loss_threshold=1.0,
                    checkpoint_path=str(pt_ckpt),
                    start_frame=0,
                )
                start_frame = 0
            except Exception as e2:
                logger.error("回退 PyTorch 后训练仍失败: %s", e2)
                trainer.save_training_state(str(pt_ckpt))
                raise

        if epoch % max(1, args.eval_every) == 0 or epoch == start_epoch:
            elapsed = time.time() - training_start
            logger.info("轮次 %5d/%d | 损失: %.6f | 耗时: %s | 高斯数: %d",
                        epoch, args.num_epochs, avg_loss, format_duration(elapsed),
                        trainer.gaussians.num_gaussians)

        if avg_loss < best_loss:
            best_loss = avg_loss
            trainer.save_training_state(str(workdir / "best_training_state.pt"))

    total_train = time.time() - training_start
    logger.info("训练完成。最佳损失: %.6f（耗时 %s）", best_loss, format_duration(total_train))

    # 步骤 5：导出
    logger.info("[5/5] 正在导出 PLY...")
    export_training_checkpoint(trainer, args.output, sh_degree=args.sh_degree)

    total = time.time() - overall_start
    logger.info("=" * 60)
    logger.info("完成！输出文件: %s", os.path.abspath(args.output))
    logger.info("总耗时: %s", format_duration(total))
    logger.info("=" * 60)


def cli(argv: list[str] = None) -> None:
    setup_logging()
    set_affinity_to_all_cores()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.max_gaussians is not None and int(args.max_gaussians) <= 0:
        logger.error("max-gaussians 必须为正整数: %s", args.max_gaussians)
        sys.exit(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        logger.error("CUDA 不可用，无法使用 --device cuda")
        sys.exit(1)

    if args.show_config:
        if args.scale is not None and not (0.0 < float(args.scale) <= 1.0):
            logger.error("scale 必须在 (0, 1] 范围内: %s", args.scale)
            sys.exit(1)
        probe_w, probe_h = probe_input_dims_for_show_config(args)
        print_render_config(resolve_device(args.device), probe_w, probe_h,
                            max_gaussians=args.max_gaussians)
        sys.exit(0)

    if args.images:
        if not os.path.isdir(args.images):
            logger.error("图片文件夹不存在: %s", args.images)
            sys.exit(1)
        try:
            n_images = len(list_image_files(args.images))
        except OSError as e:
            logger.error("无法读取图片文件夹: %s (%s)", args.images, e)
            sys.exit(1)
        if n_images == 0:
            logger.error(
                "图片文件夹中未找到支持的图片文件（jpg/jpeg/png/bmp/tif/tiff/webp）: %s",
                args.images,
            )
            sys.exit(1)
        if n_images < 2:
            logger.error("图片集至少需要 2 张图片: %s（当前 %d 张）", args.images, n_images)
            sys.exit(1)
    else:
        if not os.path.isfile(args.video):
            logger.error("视频文件不存在: %s", args.video)
            sys.exit(1)

    run_pipeline(args)


if __name__ == "__main__":
    cli()
