"""进程内帧图像内存缓存与帧懒加载（LazyFrames / 帧文件读取）。"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Dict, Iterable, List, Optional, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# 默认上限 1.5 GiB（约 250 帧 1080p BGR / 580 帧 720p BGR）
DEFAULT_MAX_BYTES = 1_500 * 1024 * 1024


class FrameCache:
    """线程安全的 LRU 帧图像缓存（值为只读 BGR ndarray）。"""

    def __init__(self, max_bytes: int = DEFAULT_MAX_BYTES):
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.RLock()
        self._store: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    # ---- 内部 ----
    @staticmethod
    def _key(path: str) -> str:
        try:
            return os.path.abspath(path)
        except Exception:
            return path

    @staticmethod
    def _freeze(arr: np.ndarray) -> np.ndarray:
        if arr.flags.writeable:
            arr.flags.writeable = False
        return arr

    def _evict_locked(self) -> None:
        while self._bytes > self.max_bytes and self._store:
            _, old = self._store.popitem(last=False)
            self._bytes -= int(old.nbytes)
            self._evictions += 1

    # ---- 公共 ----
    def get(self, path: str) -> Optional[np.ndarray]:
        """命中返回只读 ndarray；读盘失败返回 None（同 cv2.imread）。"""
        if not path:
            return None
        if self.max_bytes <= 0:
            return cv2.imread(path, cv2.IMREAD_COLOR)

        key = self._key(path)
        with self._lock:
            hit = self._store.get(key)
            if hit is not None:
                self._store.move_to_end(key)
                self._hits += 1
                return hit

        # 读盘放在锁外，避免长 IO 阻塞其他线程
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            with self._lock:
                self._misses += 1
            return None
        img = self._freeze(img)

        with self._lock:
            # 二次检查：其他线程可能刚放进来
            exist = self._store.get(key)
            if exist is not None:
                self._store.move_to_end(key)
                self._hits += 1
                return exist
            self._store[key] = img
            self._bytes += int(img.nbytes)
            self._misses += 1
            self._evict_locked()
        return img

    def preload(self, paths: Iterable[str],
                max_items: Optional[int] = None) -> int:
        """缓存占用达到 max_bytes 的 90% 即停止预加载（为后续读取留余量）。"""
        if self.max_bytes <= 0:
            return 0
        items = list(paths)
        if max_items is not None:
            items = items[:max_items]
        budget = int(self.max_bytes * 0.9)
        loaded = 0
        t0 = time.time()
        for p in items:
            if self._bytes >= budget:
                logger.info(
                    "[frame_cache] 预加载提前停止：已达预算 %.1f/%.1f MiB",
                    self._bytes / 1048576, self.max_bytes / 1048576,
                )
                break
            if self.get(p) is not None:
                loaded += 1
        logger.info(
            "[frame_cache] 预加载 %d/%d 帧，占用 %.1f MiB / %.1f MiB，耗时 %.1fs",
            loaded, len(items),
            self._bytes / 1048576, self.max_bytes / 1048576,
            time.time() - t0,
        )
        return loaded

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._bytes = 0

    def stats(self) -> Dict[str, float]:
        with self._lock:
            total = self._hits + self._misses
            return {
                "items": len(self._store),
                "bytes": self._bytes,
                "max_bytes": self.max_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "hit_rate": (self._hits / total) if total else 0.0,
            }


# ---- 进程级默认缓存 ----
_DEFAULT_CACHE: Optional[FrameCache] = None
_DEFAULT_LOCK = threading.Lock()


def configure(max_bytes: Optional[int] = None,
              preload: Optional[Iterable[str]] = None,
              preload_limit: Optional[int] = None) -> FrameCache:
    """配置并返回进程级默认缓存。max_bytes=None 复用现有实例（无则按默认上限创建）；<=0 禁用缓存；preload 可选立即预热。"""
    global _DEFAULT_CACHE
    with _DEFAULT_LOCK:
        if _DEFAULT_CACHE is None or max_bytes is not None:
            _DEFAULT_CACHE = FrameCache(
                max_bytes if max_bytes is not None else DEFAULT_MAX_BYTES
            )
    cache = _DEFAULT_CACHE
    if preload:
        cache.preload(preload, max_items=preload_limit)
    return cache


def get_default_cache() -> FrameCache:
    global _DEFAULT_CACHE
    if _DEFAULT_CACHE is None:
        with _DEFAULT_LOCK:
            if _DEFAULT_CACHE is None:
                _DEFAULT_CACHE = FrameCache()
    return _DEFAULT_CACHE


def get_image(path: str) -> Optional[np.ndarray]:
    return get_default_cache().get(path)


def preload_images(paths: Iterable[str],
                   max_items: Optional[int] = None) -> int:
    return get_default_cache().preload(paths, max_items=max_items)


def clear_cache() -> None:
    get_default_cache().clear()


def cache_stats() -> Dict[str, float]:
    return get_default_cache().stats()


# ---- 帧懒加载（LazyFrames） ----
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
