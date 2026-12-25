"""视频 / 图片集转 3D 高斯泼溅 — PySide6 图形界面。"""

import html
import logging
import math
import os
import sys
import time
import threading
from dataclasses import replace
from pathlib import Path
from io import BytesIO
from typing import Optional, Dict, Any

import cv2
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import psutil

logger = logging.getLogger(__name__)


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


from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QFileDialog, QProgressBar, QTextEdit,
    QScrollArea, QMessageBox, QStackedWidget, QFormLayout, QListWidget,
    QFrame, QCheckBox, QProxyStyle, QStyle, QScrollBar,
)
from PySide6.QtCore import (
    Qt, QThread, Signal, QPoint, QPropertyAnimation, QTimer, QEvent, QRectF,
)
from PySide6.QtGui import (
    QPixmap, QImage, QFont, QColor, QPainter, QPen, QPainterPath,
    QTextCursor, QTextBlockFormat, QTextCharFormat, QCursor,
)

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


def _switch_trainer_to_pytorch(trainer, device, image_width, image_height):
    """NVRTC 运行期失败时由 GUI 切换 PyTorch 逐像素后端（按 PyTorch 档位重算并修剪超限高斯）。"""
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


def _select_backend_and_config(device, image_width=None, image_height=None):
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


# ---------------------------------------------------------------------------
# 设计系统
# ---------------------------------------------------------------------------
# 色板：bg / bg_sidebar 为窗口与侧栏底；bg_panel / bg_card 依次提亮一档分层；
#       按钮在卡片底色上再提亮一档（btn_bg + btn_border），确保清晰可辨；
#       accent 为唯一强调色（进度条 / 主按钮 / 选中态），success / danger 仅用于语义操作。
# 间距刻度：4 / 8 / 12 / 16 / 20 / 24（SPACING_1..6）；圆角刻度：4 / 8 / 12（细节 2 / 6 / 10）。
# 字体：FONT_SANS；主标题 19px SemiBold、页面标题 16px SemiBold、卡片标题 14px SemiBold、
#       步骤标题 / 副标题 / 表单标签 13px、正文/输入/按钮/选项 13px、
#       辅助/状态 11px、日志 12px 等宽；
#       粗体标签统一 font-weight: 600 + letter-spacing: 0.2px（按钮/激活页签仅 600，无字距）。
# 状态：交互控件显式定义 hover / pressed / focus / disabled；不使用渐变、阴影与 3D 边。
C = {
    "bg":                 "#0a0c10",
    "bg_sidebar":         "#0e1116",
    "bg_panel":           "#131822",
    "bg_card":            "#161b23",
    "bg_input":           "#0a0c10",
    "bg_hover":           "#1c2431",
    "bg_pressed":         "#0e131c",
    "bg_sunken":          "#141a24",
    "bg_log":             "#080a0e",
    "bg_popup":           "#171d27",
    "bg_dropdown":        "#1c2534",
    "bg_dropdown_hover":  "#2c384b",
    "border_dropdown":    "#3d4d65",
    "bg_item_hover":      "#1f2733",
    "bg_selected":        "#2a446d",
    "border":             "#222a36",
    "border_light":       "#1a212b",
    "border_hover":       "#2f3947",
    "border_focus":       "#4c8dff",
    "text_primary":       "#e7ecf3",
    "text_secondary":     "#98a2b3",
    "text_muted":         "#5d6675",
    "text_log":           "#b8c2cf",
    "text_disabled":      "#6f7d90",
    "accent":             "#4c8dff",
    "accent_hover":       "#6ba0ff",
    "accent_pressed":     "#3a78e0",
    "accent_focus":       "#a9c8ff",
    "accent_text":        "#6ba0ff",
    "success":            "#34d399",
    "success_bg":         "#1c8a5f",
    "success_hover":      "#25a374",
    "success_pressed":    "#147250",
    "danger":             "#f87171",
    "danger_bg":          "#a12c2c",
    "danger_hover":       "#bb3737",
    "danger_pressed":     "#872323",
    "danger_fg":          "#fff1f1",
    "warning":            "#e5a84b",
    "purple":             "#6b7fa8",
    "point_cloud":        "#6b7fa8",
    "title":              "#e7ecf3",
    "btn_bg":             "#223044",
    "btn_hover":          "#2d3e56",
    "btn_pressed":        "#182333",
    "btn_border":         "#3b4e68",
    "btn_hover_border":   "#56769f",
    "btn_pressed_border": "#2c3b50",
    "btn_disabled_bg":    "#1a2230",
    "btn_disabled_fg":    "#6f7d90",
    "btn_disabled_border": "#2e3a4a",
    "tab_active":         "#283548",
    "tab_active_hover":   "#33445b",
    "tab_active_border":  "#46618a",
    "scrollbar_hover":    "#3a4453",
    "checkbox_disabled":  "#2a3a55",
    "on_accent":          "#ffffff",
}

FONT_SANS = 'Inter, "Segoe UI Variable", "Segoe UI", "Microsoft YaHei UI", system-ui, sans-serif'
FONT_MONO = '"JetBrains Mono", "Consolas", monospace'

RADIUS_XS = 2
RADIUS_SM = 4
RADIUS_INPUT = 6
RADIUS_BTN = 8
RADIUS_LG = 10
RADIUS_CARD = 12

SPACING_1 = 4
SPACING_2 = 8
SPACING_3 = 12
SPACING_4 = 16
SPACING_5 = 20
SPACING_6 = 24
FORM_LABEL_WIDTH = 104

_LABEL_PX = {9: 11, 10: 11, 11: 13, 12: 14, 13: 14, 14: 16, 15: 16, 16: 17, 18: 19}


def label_qss(color, font_size, bold=False):
    px = _LABEL_PX.get(font_size, font_size)
    weight = "600" if bold else "400"
    tracking = " letter-spacing: 0.2px;" if bold else ""
    return (
        f"color: {color}; font-size: {px}px; font-weight: {weight};{tracking} "
        f"font-family: {FONT_SANS}; background: transparent;"
    )


def card_bg():
    return (
        f"RoundedCard {{ background-color: {C['bg_card']}; "
        f"border: 1px solid {C['border']}; "
        f"border-radius: {RADIUS_CARD}px; }}"
    )


def line_edit_qss(selector="QLineEdit"):
    return f"""
        {selector} {{
            background-color: {C['bg_input']};
            color: {C['text_primary']};
            border: 1px solid {C['border']};
            border-radius: {RADIUS_INPUT}px;
            padding: {SPACING_2}px {SPACING_3}px;
            font-size: 13px;
            font-family: {FONT_SANS};
            selection-background-color: {C['accent']};
            selection-color: {C['on_accent']};
        }}
        {selector}:hover {{ border-color: {C['border_hover']}; }}
        {selector}:focus {{
            border: 1px solid {C['border_focus']};
        }}
        {selector}:disabled {{
            background-color: {C['btn_disabled_bg']};
            color: {C['btn_disabled_fg']};
            border-color: {C['btn_disabled_border']};
        }}
    """


def _spin_button_qss():
    return f"""
        QPushButton {{
            background-color: {C['btn_bg']};
            color: {C['text_primary']};
            border: 1px solid {C['btn_border']};
            border-radius: {RADIUS_SM}px;
            font-size: 13px;
            font-weight: 500;
            padding: 0;
            font-family: {FONT_SANS};
        }}
        QPushButton:focus {{ border-color: {C['border_focus']}; color: {C['accent_text']}; }}
        QPushButton:hover {{
            background-color: {C['btn_hover']};
            border-color: {C['btn_hover_border']};
            color: {C['accent_text']};
        }}
        QPushButton:pressed {{
            background-color: {C['btn_pressed']};
            border-color: {C['btn_pressed_border']};
            color: {C['accent_text']};
        }}
        QPushButton:disabled {{
            background-color: {C['btn_disabled_bg']};
            color: {C['btn_disabled_fg']};
            border-color: {C['btn_disabled_border']};
        }}
    """


def _spin_edit_qss():
    return f"""
        QLineEdit {{
            background-color: {C['bg_input']};
            color: {C['text_primary']};
            border: 1px solid {C['border']};
            border-radius: {RADIUS_INPUT}px;
            padding: 2px 4px;
            font-size: 13px;
            font-family: {FONT_SANS};
            selection-background-color: {C['accent']};
            selection-color: {C['on_accent']};
        }}
        QLineEdit:hover {{ border-color: {C['border_hover']}; }}
        QLineEdit:focus {{ border: 2px solid {C['border_focus']}; padding: 1px 3px; }}
        QLineEdit:disabled {{
            background-color: {C['btn_disabled_bg']};
            color: {C['btn_disabled_fg']};
            border-color: {C['btn_disabled_border']};
        }}
    """


def button_qss(bg, fg, border, hover_bg, hover_border, pressed_bg, pressed_border,
               focus_border=None, radius=RADIUS_BTN, font_size=13, font_weight=500):
    focus_border = focus_border or C["border_focus"]
    return f"""
        QPushButton {{
            background-color: {bg};
            color: {fg};
            border: 1px solid {border};
            border-radius: {radius}px;
            padding: {SPACING_2}px {SPACING_4}px;
            font-size: {font_size}px;
            font-weight: {font_weight};
            font-family: {FONT_SANS};
        }}
        QPushButton:focus {{ border-color: {focus_border}; }}
        QPushButton:hover {{ background-color: {hover_bg}; border-color: {hover_border}; }}
        QPushButton:pressed {{ background-color: {pressed_bg}; border-color: {pressed_border}; }}
        QPushButton:disabled {{
            background-color: {C['btn_disabled_bg']};
            color: {C['btn_disabled_fg']};
            border-color: {C['btn_disabled_border']};
        }}
    """


TAB_QSS = f"""
    QPushButton#tabBtnActive {{
        background-color: {C['tab_active']};
        color: {C['text_primary']};
        border: 1px solid {C['tab_active_border']};
        border-radius: {RADIUS_INPUT}px;
        padding: 8px 16px;
        font-size: 13px;
        font-weight: 600;
        font-family: {FONT_SANS};
    }}
    QPushButton#tabBtnActive:focus {{ border-color: {C['border_focus']}; }}
    QPushButton#tabBtnActive:hover {{ background-color: {C['tab_active_hover']}; }}
    QPushButton#tabBtnActive:pressed {{ background-color: {C['bg_pressed']}; }}
    QPushButton#tabBtnActive:disabled {{ color: {C['text_disabled']}; }}

    QPushButton#tabBtnInactive {{
        background-color: transparent;
        color: {C['text_secondary']};
        border: 1px solid transparent;
        border-radius: {RADIUS_INPUT}px;
        padding: 8px 16px;
        font-size: 13px;
        font-weight: 500;
        font-family: {FONT_SANS};
    }}
    QPushButton#tabBtnInactive:focus {{ border-color: {C['border_focus']}; }}
    QPushButton#tabBtnInactive:hover {{
        background-color: {C['btn_bg']};
        color: {C['text_primary']};
        border-color: {C['btn_border']};
    }}
    QPushButton#tabBtnInactive:pressed {{ background-color: {C['bg_pressed']}; }}
    QPushButton#tabBtnInactive:disabled {{ color: {C['text_disabled']}; }}
"""


def _scrollbar_qss():
    return f"""
        QScrollBar:vertical {{
            background: transparent; width: 6px; margin: 0; border: none;
        }}
        QScrollBar::handle:vertical {{
            background: transparent; border-radius: 3px; min-height: {SPACING_6}px;
        }}
        QScrollBar[hovered="true"]::handle:vertical {{ background: {C['tab_active_border']}; }}
        QScrollBar::handle:vertical:hover {{ background: {C['scrollbar_hover']}; }}
        QScrollBar::handle:vertical:pressed {{ background: {C['scrollbar_hover']}; }}
        QScrollBar::handle:vertical:disabled {{ background: transparent; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
            height: 0px; width: 0px; border: none; background: transparent;
        }}
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}

        QScrollBar:horizontal {{
            background: transparent; height: 6px; margin: 0; border: none;
        }}
        QScrollBar::handle:horizontal {{
            background: transparent; border-radius: 3px; min-width: {SPACING_6}px;
        }}
        QScrollBar[hovered="true"]::handle:horizontal {{ background: {C['tab_active_border']}; }}
        QScrollBar::handle:horizontal:hover {{ background: {C['scrollbar_hover']}; }}
        QScrollBar::handle:horizontal:pressed {{ background: {C['scrollbar_hover']}; }}
        QScrollBar::handle:horizontal:disabled {{ background: transparent; }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
            height: 0px; width: 0px; border: none; background: transparent;
        }}
        QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: transparent; }}
    """


# ---------------------------------------------------------------------------
# 自定义控件
# ---------------------------------------------------------------------------

class AppStyle(QProxyStyle):
    """在 QProxyStyle 层自绘复选框指示器，保证 checked 对勾稳定显示。"""

    def pixelMetric(self, metric, option=None, widget=None):
        if metric in (QStyle.PM_IndicatorWidth, QStyle.PM_IndicatorHeight):
            return 14
        if metric == QStyle.PM_CheckBoxLabelSpacing:
            return SPACING_2
        return super().pixelMetric(metric, option, widget)

    def drawPrimitive(self, element, option, painter, widget=None):
        if element not in (QStyle.PE_IndicatorCheckBox,
                           QStyle.PE_IndicatorItemViewItemCheck):
            return super().drawPrimitive(element, option, painter, widget)

        state = option.state
        enabled = bool(state & QStyle.State_Enabled)
        hover = bool(state & QStyle.State_MouseOver)
        sunken = bool(state & QStyle.State_Sunken)
        checked = bool(state & QStyle.State_On)
        focused = bool(state & QStyle.State_HasFocus)

        if not enabled:
            if checked:
                fill = border = C["checkbox_disabled"]
            else:
                fill, border = C["bg_sidebar"], C["border_light"]
            check_color = C["text_log"]
        elif checked:
            if sunken:
                fill = C["accent_pressed"]
            elif hover:
                fill = C["accent_hover"]
            else:
                fill = C["accent"]
            border = C["accent_focus"] if focused else fill
            check_color = C["on_accent"]
        else:
            fill = C["bg_sunken"] if sunken else C["bg_input"]
            border = C["border_focus"] if (hover or focused) else C["border_hover"]
            check_color = C["on_accent"]

        rect = option.rect
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.translate(rect.x(), rect.y())
        box = QRectF(0.5, 0.5, 13.0, 13.0)
        painter.setPen(QPen(QColor(border), 1.0))
        painter.setBrush(QColor(fill))
        painter.drawRoundedRect(box, 4, 4)

        if checked:
            path = QPainterPath()
            path.moveTo(3.6, 7.3)
            path.lineTo(5.9, 9.6)
            path.lineTo(10.5, 4.4)
            pen = QPen(QColor(check_color), 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(path)
        painter.restore()


class RoundedCard(QFrame):
    """带圆角与细边框的卡片容器。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(card_bg())
        self.setContentsMargins(0, 0, 0, 0)


class StyledLabel(QLabel):
    def __init__(self, text="", font_size=11, color=None, bold=False, parent=None):
        super().__init__(text, parent)
        c = color or C["text_secondary"]
        self.setStyleSheet(label_qss(c, font_size, bold))


class StyledSpinBox(QWidget):
    """带 +/- 按钮的整数输入框。"""

    valueChanged = Signal(int)

    def __init__(self, parent=None, formatter=None):
        super().__init__(parent)
        self._value = 0
        self._min_val = 0
        self._max_val = 9999
        self._single_step = 1
        self._formatter = formatter or str
        self._read_only = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        btn_style = _spin_button_qss()
        self._btn_down = QPushButton("−", self)
        self._btn_down.setFixedSize(26, 30)
        self._btn_down.setCursor(Qt.PointingHandCursor)
        self._btn_down.setStyleSheet(btn_style)
        self._btn_down.clicked.connect(self._decrement)

        self._edit = QLineEdit(self)
        self._edit.setAlignment(Qt.AlignCenter)
        self._edit.setMaxLength(16)
        self._edit.setText(self._formatter(self._value))
        self._edit.setStyleSheet(_spin_edit_qss())
        self._edit.returnPressed.connect(self._commit_value)
        self._edit.editingFinished.connect(self._commit_value)

        self._btn_up = QPushButton("+", self)
        self._btn_up.setFixedSize(26, 30)
        self._btn_up.setCursor(Qt.PointingHandCursor)
        self._btn_up.setStyleSheet(btn_style)
        self._btn_up.clicked.connect(self._increment)

        layout.addWidget(self._btn_down)
        layout.addWidget(self._edit)
        layout.addWidget(self._btn_up)
        layout.addStretch(1)

        self._apply_edit_width()

    def _apply_edit_width(self):
        lo_txt = self._formatter(self._min_val)
        hi_txt = self._formatter(self._max_val)
        widest = lo_txt if len(lo_txt) > len(hi_txt) else hi_txt
        fm = self._edit.fontMetrics()
        text_w = fm.horizontalAdvance(widest)
        self._edit.setFixedWidth(max(int(text_w + 28), 64))

    def _increment(self):
        if self._read_only:
            return
        self._set_value(min(self._value + self._single_step, self._max_val))

    def _decrement(self):
        if self._read_only:
            return
        self._set_value(max(self._value - self._single_step, self._min_val))

    def _set_value(self, val):
        if val != self._value:
            self._value = val
            self._edit.setText(self._formatter(val))
            self.valueChanged.emit(val)

    def _commit_value(self):
        if self._read_only:
            return
        try:
            raw = self._edit.text().replace(",", "").replace("，", "").strip()
            val = int(raw)
            self._set_value(max(self._min_val, min(self._max_val, val)))
        except ValueError:
            self._edit.setText(self._formatter(self._value))

    def setValue(self, val):
        val = max(self._min_val, min(self._max_val, val))
        if val == self._value:
            self._edit.setText(self._formatter(val))
        else:
            self._set_value(val)

    def value(self):
        return self._value

    def setRange(self, lo, hi):
        self._min_val = lo
        self._max_val = hi
        self._apply_edit_width()

    def setSingleStep(self, step):
        self._single_step = step

    def set_placeholder(self, text):
        """显示占位文本（不改变内部数值，通常配合 set_read_only(True) 使用）。"""
        self._edit.setText(text)

    def set_read_only(self, read_only):
        """只读状态：禁止输入与加减，但保持控件启用以便悬停提示正常显示。"""
        self._read_only = bool(read_only)
        self._edit.setReadOnly(self._read_only)

    def is_read_only(self):
        return self._read_only


class StyledDoubleSpinBox(QWidget):
    """带 +/- 按钮的浮点输入框。"""

    valueChanged = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._value = 0.0
        self._min_val = 0.0
        self._max_val = 9999.0
        self._single_step = 1.0

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        btn_style = _spin_button_qss()
        self._btn_down = QPushButton("−", self)
        self._btn_down.setFixedSize(26, 30)
        self._btn_down.setCursor(Qt.PointingHandCursor)
        self._btn_down.setStyleSheet(btn_style)
        self._btn_down.clicked.connect(self._decrement)

        self._edit = QLineEdit(self)
        self._edit.setAlignment(Qt.AlignCenter)
        self._edit.setMaxLength(12)
        self._edit.setText(str(self._value))
        self._edit.setStyleSheet(_spin_edit_qss())
        self._edit.returnPressed.connect(self._commit_value)
        self._edit.editingFinished.connect(self._commit_value)

        self._btn_up = QPushButton("+", self)
        self._btn_up.setFixedSize(26, 30)
        self._btn_up.setCursor(Qt.PointingHandCursor)
        self._btn_up.setStyleSheet(btn_style)
        self._btn_up.clicked.connect(self._increment)

        layout.addWidget(self._btn_down)
        layout.addWidget(self._edit)
        layout.addWidget(self._btn_up)
        layout.addStretch(1)

        self._apply_edit_width()

    def _apply_edit_width(self):
        def _fmt(v):
            return f"{v:g}"
        lo_txt = _fmt(self._min_val)
        hi_txt = _fmt(self._max_val)
        widest = lo_txt if len(lo_txt) > len(hi_txt) else hi_txt
        fm = self._edit.fontMetrics()
        text_w = fm.horizontalAdvance(widest)
        self._edit.setFixedWidth(max(int(text_w + 28), 64))

    def _increment(self):
        self._set_value(min(self._value + self._single_step, self._max_val))

    def _decrement(self):
        self._set_value(max(self._value - self._single_step, self._min_val))

    def _set_value(self, val):
        if abs(val - self._value) > 1e-10:
            self._value = val
            self._edit.setText(f"{val:g}")
            self.valueChanged.emit(val)

    def _commit_value(self):
        try:
            val = float(self._edit.text())
            self._set_value(max(self._min_val, min(self._max_val, val)))
        except ValueError:
            self._edit.setText(str(self._value))

    def setValue(self, val):
        val = max(self._min_val, min(self._max_val, val))
        if val == self._value:
            self._edit.setText(f"{val:g}")
        else:
            self._set_value(val)

    def value(self):
        return self._value

    def setRange(self, lo, hi):
        self._min_val = lo
        self._max_val = hi
        self._apply_edit_width()

    def setSingleStep(self, step):
        self._single_step = step


class _ChevronButton(QPushButton):
    """自绘下拉箭头，避免依赖字体中的 ▼ 字形。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._open = False
        self.setFixedSize(30, 34)
        self.setFocusPolicy(Qt.NoFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_Hover, True)

    def set_open(self, is_open: bool):
        is_open = bool(is_open)
        if self._open != is_open:
            self._open = is_open
            self.update()

    def enterEvent(self, event):
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        if self.isEnabled() and (self.underMouse() or self._open or self.isDown()):
            if self.isDown():
                bg = QColor(C["bg_pressed"])
            elif self._open:
                bg = QColor(C["bg_hover"])
            else:
                bg = QColor(C["bg_item_hover"])
            p.setPen(Qt.NoPen)
            p.setBrush(bg)
            p.drawRoundedRect(
                QRectF(3, 5, self.width() - 6, self.height() - 10),
                RADIUS_SM, RADIUS_SM,
            )
        if not self.isEnabled():
            color = QColor(C["text_disabled"])
        elif self.isDown():
            color = QColor(C["accent_text"])
        elif self._open or self.underMouse():
            color = QColor(C["text_primary"])
        else:
            color = QColor(C["text_secondary"])
        pen = QPen(color, 1.7)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.translate(self.width() / 2.0, self.height() / 2.0)
        if self._open:
            p.rotate(180.0)
        path = QPainterPath()
        path.moveTo(-4.2, -2.0)
        path.lineTo(0.0, 2.2)
        path.lineTo(4.2, -2.0)
        p.drawPath(path)
        p.end()


class StyledComboBox(QWidget):
    """自绘下拉框，弹出独立 QFrame 列表。"""

    currentTextChanged = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items = []
        self._current_index = -1
        self._is_open = False
        self._closing_by_code = False
        self._suppress_arrow_toggle_until = 0.0

        self.setObjectName("styledCombo")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setFocusPolicy(Qt.StrongFocus)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._display = QLabel("—")
        self._display.setObjectName("comboDisplay")
        self._display.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        layout.addWidget(self._display, stretch=1)

        self._arrow_btn = _ChevronButton()
        self._arrow_btn.setObjectName("comboArrow")
        self._arrow_btn.clicked.connect(self._toggle_popup)
        layout.addWidget(self._arrow_btn)

        self.setStyleSheet(f"""
            #styledCombo {{
                background-color: {C['bg_input']};
                border: 1px solid {C['border_dropdown']};
                border-radius: {RADIUS_INPUT}px;
            }}
            #styledCombo:hover {{ border-color: {C['btn_hover_border']}; }}
            #styledCombo:focus, #styledCombo[open="true"] {{
                border-color: {C['border_focus']};
            }}
            #styledCombo:disabled {{
                background-color: {C['bg_panel']};
                border-color: {C['border_light']};
            }}
            QLabel#comboDisplay {{
                background: transparent;
                border: none;
                color: {C['text_primary']};
                padding: 0 4px 0 14px;
                font-size: 13px;
                font-family: {FONT_SANS};
            }}
            QLabel#comboDisplay:disabled {{ color: {C['text_disabled']}; }}
        """)

        self._popup = QFrame(
            None,
            Qt.Popup | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint,
        )
        self._popup.setObjectName("comboPopup")
        self._popup.setAttribute(Qt.WA_TranslucentBackground, True)
        self._popup.setStyleSheet(
            f"QFrame#comboPopup {{ background: transparent; border: none; }}"
        )
        self._popup.installEventFilter(self)
        pl = QVBoxLayout(self._popup)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(0)

        self._list_widget = QListWidget()
        self._list_widget.setObjectName("comboList")
        self._list_widget.setFrameShape(QFrame.NoFrame)
        self._list_widget.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._list_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._list_widget.setMouseTracking(True)
        self._list_widget.viewport().setMouseTracking(True)
        self._list_widget.viewport().setAttribute(Qt.WA_Hover, True)
        self._list_widget.setStyleSheet(f"""
            QListWidget#comboList {{
                background-color: {C['bg_dropdown']};
                color: {C['text_primary']};
                border: 1px solid {C['border_dropdown']};
                border-radius: {RADIUS_BTN}px;
                padding: 6px;
                font-size: 13px;
                font-family: {FONT_SANS};
                outline: none;
            }}
            QListWidget#comboList::item {{
                min-height: 30px;
                padding: 7px 10px;
                border-radius: {RADIUS_INPUT}px;
            }}
            QListWidget#comboList::item:selected {{
                background-color: {C['bg_selected']};
                color: {C['text_primary']};
            }}
            QListWidget#comboList::item:hover:!selected {{
                background-color: {C['bg_dropdown_hover']};
                color: {C['text_primary']};
            }}
            QListWidget#comboList::item:disabled {{ color: {C['text_muted']}; }}
        """)
        self._list_widget.currentRowChanged.connect(self._on_select)
        pl.addWidget(self._list_widget)

        self._anim = QPropertyAnimation(self._popup, b"windowOpacity")
        self._anim.setDuration(120)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)

    def _set_open_property(self, is_open):
        self.setProperty("open", is_open)
        self._arrow_btn.set_open(is_open)
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def eventFilter(self, obj, event):
        if obj is self._popup and event.type() in (QEvent.Hide, QEvent.Close):
            was_open = self._is_open
            self._is_open = False
            self._set_open_property(False)
            # 弹层展开时点击箭头：Qt.Popup 会先在点击外部时自动隐藏，
            # 随后箭头仍会发出 clicked；标记一次抑制，避免“收起后又立刻打开”。
            if (was_open and not self._closing_by_code
                    and self._arrow_btn.rect().contains(
                        self._arrow_btn.mapFromGlobal(QCursor.pos()))):
                self._suppress_arrow_toggle_until = time.monotonic() + 0.4
        return super().eventFilter(obj, event)

    def addItems(self, items):
        self._items = list(items)
        self._list_widget.clear()
        for item in items:
            self._list_widget.addItem(item)
        if items:
            self.setCurrentIndex(0)

    def setCurrentIndex(self, idx):
        if 0 <= idx < len(self._items):
            self._current_index = idx
            self._display.setText(self._items[idx])
            self._list_widget.setCurrentRow(idx)

    def currentIndex(self):
        return self._current_index

    def currentText(self):
        return self._items[self._current_index] if 0 <= self._current_index < len(self._items) else ""

    def _toggle_popup(self):
        if time.monotonic() < self._suppress_arrow_toggle_until:
            self._suppress_arrow_toggle_until = 0.0
            return
        if self._is_open:
            self._close_popup()
        else:
            self._open_popup()

    def _open_popup(self):
        scr = QApplication.primaryScreen().geometry()
        anchor = self.mapToGlobal(QPoint(0, self.height() + 2))
        self._popup.show()
        self._popup.raise_()
        self._popup.activateWindow()

        row_h = self._list_widget.sizeHintForRow(0)
        v = min(max(len(self._items), 1), 5)
        list_w = max(self.width(), self._list_widget.sizeHintForColumn(0) + 28)
        list_h = v * row_h + 14  # 上下 6px 内边距 + 1px 边框
        self._popup.resize(list_w, list_h)

        x = anchor.x()
        y = anchor.y()
        if x + list_w > scr.right() + 1:
            x = scr.right() + 1 - list_w
        if y + list_h > scr.bottom() + 1:
            anchor_top = self.mapToGlobal(QPoint(0, -2)).y()
            y = anchor_top - list_h
        if x < scr.left():
            x = scr.left()
        if y < scr.top():
            y = scr.top()
        self._popup.move(x, y)

        self._popup.setWindowOpacity(0.0)
        self._anim.start()
        self._is_open = True
        self._set_open_property(True)
        self._list_widget.setFocus(Qt.PopupFocusReason)

    def _close_popup(self):
        self._closing_by_code = True
        try:
            self._popup.hide()
        finally:
            self._closing_by_code = False
        self._is_open = False
        self._set_open_property(False)

    def _on_select(self, row):
        if 0 <= row < len(self._items):
            self._current_index = row
            self._display.setText(self._items[row])
            self.currentTextChanged.emit(self._items[row])
            self._close_popup()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape and self._is_open:
            self._close_popup()
        elif e.key() in (Qt.Key_Down, Qt.Key_Up, Qt.Key_Enter, Qt.Key_Space) and not self._is_open:
            self._open_popup()
        else:
            super().keyPressEvent(e)


class StyledButton(QPushButton):
    def __init__(self, text, bg_color=C["bg_card"], hover_color=None, radius=RADIUS_BTN, font_size=13, parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.PointingHandCursor)
        # 保留旧位置参数以兼容既有调用；外观统一使用设计系统令牌
        self.setStyleSheet(button_qss(
            bg=C["btn_bg"], fg=C["text_primary"], border=C["btn_border"],
            hover_bg=C["btn_hover"], hover_border=C["btn_hover_border"],
            pressed_bg=C["btn_pressed"], pressed_border=C["btn_pressed_border"],
            focus_border=C["border_focus"],
        ))


class AccentButton(StyledButton):
    def __init__(self, text, parent=None):
        super().__init__(text, parent=parent)
        self.setStyleSheet(button_qss(
            bg=C["accent"], fg=C["on_accent"], border=C["accent"],
            hover_bg=C["accent_hover"], hover_border=C["accent_hover"],
            pressed_bg=C["accent_pressed"], pressed_border=C["accent_pressed"],
            focus_border=C["accent_focus"], font_weight=600,
        ))


class SuccessButton(StyledButton):
    def __init__(self, text, parent=None):
        super().__init__(text, parent=parent)
        self.setStyleSheet(button_qss(
            bg=C["success_bg"], fg=C["on_accent"], border=C["success_hover"],
            hover_bg=C["success_hover"], hover_border=C["success"],
            pressed_bg=C["success_pressed"], pressed_border=C["success_pressed"],
            focus_border=C["accent_focus"], font_weight=600,
        ))


class DangerButton(StyledButton):
    def __init__(self, text, parent=None):
        super().__init__(text, parent=parent)
        self.setStyleSheet(button_qss(
            bg=C["danger_bg"], fg=C["danger_fg"], border=C["danger_hover"],
            hover_bg=C["danger_hover"], hover_border=C["danger"],
            pressed_bg=C["danger_pressed"], pressed_border=C["danger_pressed"],
            focus_border=C["accent_focus"], font_weight=600,
        ))


class ThinProgressBar(QProgressBar):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(4)
        self.setTextVisible(False)
        self.setValue(0)
        self.setStyleSheet(f"""
            QProgressBar {{
                background-color: {C['border_light']};
                border: none;
                border-radius: {RADIUS_XS}px;
            }}
            QProgressBar::chunk {{
                background-color: {C['accent']};
                border-radius: {RADIUS_XS}px;
            }}
        """)


class StatusDot(QWidget):
    """状态圆点：idle 灰 / running 绿 / error 红 / done 绿。"""

    def __init__(self, status="idle", parent=None):
        super().__init__(parent)
        self.setFixedSize(10, 10)
        self.status = status
        self._colors = {"idle": C["text_muted"], "running": C["success"], "error": C["danger"], "done": C["success"]}
        self.color = self._colors[status]

    def set_status(self, s):
        self.status = s
        self.color = self._colors.get(s, C["text_muted"])
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        if self.status != "idle":
            glow = QColor(self.color)
            glow.setAlpha(48)
            p.setBrush(glow)
            p.drawEllipse(0, 0, 10, 10)
        p.setBrush(QColor(self.color))
        p.drawEllipse(2, 2, 6, 6)


class LogViewer(QTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        font = QFont()
        font.setFamilies(["JetBrains Mono", "Consolas", "monospace"])
        font.setPixelSize(12)
        self.setFont(font)
        self.setStyleSheet(f"""
            QTextEdit {{
                background-color: {C['bg_log']};
                color: {C['text_log']};
                border: 1px solid {C['border_light']};
                border-radius: {RADIUS_LG}px;
                padding: 12px 14px;
                font-family: {FONT_MONO};
                font-size: 12px;
                selection-background-color: {C['accent']};
                selection-color: {C['on_accent']};
            }}
            QTextEdit:hover {{ border-color: {C['border_hover']}; }}
            QTextEdit:focus {{ border-color: {C['border_hover']}; }}
            QTextEdit:disabled {{
                background-color: {C['bg_sidebar']};
                color: {C['text_disabled']};
                border-color: {C['border_light']};
            }}
        """)

    @staticmethod
    def _line_color(msg):
        stripped = msg.lstrip()
        if stripped.startswith(("[ERR]", "[ERROR]")):
            return C["danger"]
        if stripped.startswith("[WARN]"):
            return C["warning"]
        if stripped.startswith(("[OK]", "[DONE]")):
            return C["success"]
        if stripped.startswith("[STOP]"):
            return C["text_secondary"]
        return C["text_log"]

    def append_log(self, msg):
        text = "" if msg is None else str(msg)
        color = self._line_color(text)
        lines = text.split("\n")
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.End)
        doc_empty = (
            self.document().blockCount() == 1
            and not self.document().firstBlock().text()
        )
        for idx, line in enumerate(lines):
            if idx > 0 or not doc_empty:
                cursor.insertBlock()
            char_fmt = QTextCharFormat()
            char_fmt.setForeground(QColor(color))
            # 普通行先复位当前字符格式，避免继承上一行的彩色；
            # 存在选区时跳过，防止 setCurrentCharFormat 改写已选文本的着色
            if not self.textCursor().hasSelection():
                self.setCurrentCharFormat(char_fmt)
            cursor.setCharFormat(char_fmt)
            escaped = html.escape(line)
            leading = len(escaped) - len(escaped.lstrip(" "))
            if leading:
                escaped = "&nbsp;" * leading + escaped[leading:]
            cursor.insertHtml(
                f'<span style="color: {color}; white-space: pre-wrap;">{escaped}</span>'
            )
            block_fmt = QTextBlockFormat()
            block_fmt.setLineHeight(155.0, QTextBlockFormat.ProportionalHeight.value)
            cursor.setBlockFormat(block_fmt)
        sb = self.verticalScrollBar()
        sb.setValue(sb.maximum())


class PreviewImage(QLabel):
    """输入预览占位图（视频中间帧或图片集中间图片）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 260)
        self.setMaximumSize(560, 380)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(f"""
            QLabel {{
                background-color: {C['bg']};
                border: 1px solid {C['border_light']};
                border-radius: {RADIUS_LG}px;
                color: {C['text_muted']};
                font-size: 13px;
                font-family: {FONT_SANS};
            }}
        """)
        self.setText("选择视频或图片集以预览")

    def set_image(self, img):
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, c = img.shape
        qimg = QImage(img.tobytes(), w, h, w * c, QImage.Format_RGB888)
        self.setPixmap(QPixmap.fromImage(qimg).scaled(self.width() - 4, self.height() - 4, Qt.KeepAspectRatio, Qt.SmoothTransformation))


# ---------------------------------------------------------------------------
# 损失曲线页
# ---------------------------------------------------------------------------

class LossCurvePage(QWidget):
    """两幅 matplotlib 图：帧损失 + 轮次平均损失。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(SPACING_3)

        layout.addWidget(StyledLabel("损失曲线", font_size=14, bold=True, color=C["title"]))

        fc = RoundedCard()
        fl = QVBoxLayout(fc)
        fl.setContentsMargins(18, 16, 18, 16)
        fl.setSpacing(SPACING_3)
        fl.addWidget(StyledLabel("本轮每帧损失", font_size=12, bold=True, color=C["text_primary"]))
        self.frame_image = QLabel()
        self.frame_image.setAlignment(Qt.AlignCenter)
        self.frame_image.setMinimumHeight(240)
        self.frame_image.setStyleSheet(f"""
            QLabel {{
                background-color: {C['bg']};
                border: 1px solid {C['border_light']};
                border-radius: {RADIUS_LG}px;
                color: {C['text_muted']};
                font-size: 13px;
                font-family: {FONT_SANS};
            }}
        """)
        self.frame_image.setText("暂无数据")
        fl.addWidget(self.frame_image, stretch=1)
        layout.addWidget(fc, stretch=1)

        ec = RoundedCard()
        el = QVBoxLayout(ec)
        el.setContentsMargins(18, 16, 18, 16)
        el.setSpacing(SPACING_3)
        el.addWidget(StyledLabel("每轮平均损失", font_size=12, bold=True, color=C["text_primary"]))
        self.epoch_image = QLabel()
        self.epoch_image.setAlignment(Qt.AlignCenter)
        self.epoch_image.setMinimumHeight(240)
        self.epoch_image.setStyleSheet(f"""
            QLabel {{
                background-color: {C['bg']};
                border: 1px solid {C['border_light']};
                border-radius: {RADIUS_LG}px;
                color: {C['text_muted']};
                font-size: 13px;
                font-family: {FONT_SANS};
            }}
        """)
        self.epoch_image.setText("暂无数据")
        el.addWidget(self.epoch_image, stretch=1)
        layout.addWidget(ec, stretch=1)

        self._mpl_style = {
            "figure.facecolor": C["bg"],
            "axes.facecolor": C["bg"],
            "grid.color": C["border_light"],
            "grid.alpha": 0.9,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.edgecolor": C["border"],
            "axes.labelcolor": C["text_secondary"],
            "axes.titlecolor": C["title"],
            "text.color": C["text_secondary"],
            "xtick.color": C["text_muted"],
            "ytick.color": C["text_muted"],
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei UI", "Segoe UI", "DejaVu Sans"],
            "font.size": 11,
            "lines.linewidth": 2.2,
            "lines.markersize": 4,
        }

    def update_from_data(self, data):
        if data.get("type") == "frame":
            self._render_frame_chart(data.get("data", []))
        elif data.get("type") == "epoch":
            self._render_epoch_chart(data.get("data", []))

    def _render_frame_chart(self, losses):
        with plt.style.context(self._mpl_style):
            fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
            fig.patch.set_facecolor(C["bg"])
            ax.set_facecolor(C["bg"])
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if not losses:
                ax.text(0.5, 0.5, "暂无数据", transform=ax.transAxes, ha="center", va="center", color=C["text_muted"], fontsize=13)
            else:
                xs = [l[1] for l in losses]
                ys = [l[2] for l in losses]
                if len(xs) > 500:
                    step = max(1, len(xs) // 500)
                    xs_s = xs[::step]
                    ys_s = ys[::step]
                else:
                    xs_s, ys_s = xs, ys
                ax.plot(xs_s, ys_s, color=C["accent"], linewidth=2.0, alpha=0.9, marker=".", markersize=2, markeredgewidth=0)
                ax.fill_between(xs_s, ys_s, alpha=0.15, color=C["accent"])
                ax.set_xlabel("帧索引", color=C["text_secondary"], fontsize=12, labelpad=8)
                ax.set_ylabel("损失值", color=C["text_secondary"], fontsize=12, labelpad=8)
                ax.set_title(f"当前轮次帧损失 · {len(losses)} 帧", color=C["title"], fontsize=14, pad=12)
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                if len(xs_s) == 1:
                    ax.set_xticks([int(xs_s[0])])
                ax.grid(True, color=C["border_light"], linestyle="--", linewidth=0.6, alpha=0.9)
                if ys:
                    ax.set_ylim(max(0, np.min(ys) * 0.9), np.percentile(ys, 98) * 1.1)

            fig.tight_layout()
            self._set_pixmap(self.frame_image, fig)
            plt.close(fig)

    def _render_epoch_chart(self, losses):
        with plt.style.context(self._mpl_style):
            fig, ax = plt.subplots(figsize=(8, 3.2), dpi=150)
            fig.patch.set_facecolor(C["bg"])
            ax.set_facecolor(C["bg"])
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if not losses:
                ax.text(0.5, 0.5, "暂无数据", transform=ax.transAxes, ha="center", va="center", color=C["text_muted"], fontsize=13)
            else:
                epochs = [l[0] for l in losses]
                values = [l[1] for l in losses]
                ax.plot(epochs, values, color=C["accent"], linewidth=2.4, alpha=0.9, marker="o", markersize=6, markeredgewidth=0, markerfacecolor=C["accent_hover"])
                ax.fill_between(epochs, values, alpha=0.12, color=C["accent"])
                ax.set_xlabel("训练轮次", color=C["text_secondary"], fontsize=12, labelpad=8)
                ax.set_ylabel("平均损失", color=C["text_secondary"], fontsize=12, labelpad=8)
                ax.set_title(f"轮次平均损失 · {len(epochs)} 轮", color=C["title"], fontsize=14, pad=12)
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                if len(epochs) == 1:
                    ax.set_xticks([int(epochs[0])])
                ax.grid(True, color=C["border_light"], linestyle="--", linewidth=0.6, alpha=0.9)
                if values:
                    # 点数不多时全部标数值，否则仅标最近 5 个；按水平间距自动分层避免重叠。
                    dpi = 150
                    axes_w_px = 0.90 * fig.get_figwidth() * dpi
                    axes_h_px = 0.82 * fig.get_figheight() * dpi
                    n = len(values)
                    ann_font = 9
                    label_chars = max(len(f"{v:.4f}") for v in values)
                    label_w_px = ann_font * dpi / 72.0 * 0.60 * label_chars
                    min_gap = label_w_px * 1.15
                    if n >= 2 and epochs[-1] != epochs[-2]:
                        px_per_pt = (axes_w_px * (epochs[-1] - epochs[-2])
                                     / (max(epochs[-1] - epochs[0], 1e-9) * 1.1))
                    else:
                        px_per_pt = axes_w_px
                    rows_all = max(1, math.ceil(min_gap / max(px_per_pt, 1e-9)))
                    if n <= 30 and rows_all <= 3:
                        rows = rows_all
                        shown = list(range(n))
                    else:
                        n_show = min(5, n)
                        rows = 1
                        while rows < 3 and n_show > rows and rows * px_per_pt < min_gap:
                            rows += 1
                        if n_show > rows and rows * px_per_pt < min_gap:
                            n_show = min(3, n)
                            rows = 3 if n_show >= 3 else n_show
                        shown = [n - 1 - k for k in range(n_show)]

                    lo, hi = min(values), max(values)
                    span = max(hi - lo, abs(hi) * 0.05, 1e-6)
                    lower = max(0.0, lo - span * 0.6)
                    head_px = (14 + (rows - 1) * 18) * (dpi / 72.0) + ann_font * (dpi / 72.0) + 8
                    head_frac = min(0.45, head_px / axes_h_px)
                    upper = hi + max(hi - lower, 1e-9) * head_frac / max(1e-6, 1.0 - head_frac)
                    ax.set_ylim(lower, upper)

                    for k, idx in enumerate(shown):
                        level = k % rows
                        ax.annotate(
                            f"{values[idx]:.4f}", (epochs[idx], values[idx]),
                            textcoords="offset points",
                            xytext=(0, 14 + level * 18),
                            ha="center", va="bottom", fontsize=ann_font,
                            color=C["text_secondary"],
                            arrowprops=dict(arrowstyle="-", color=C["text_muted"], lw=0.7),
                        )

            fig.tight_layout()
            self._set_pixmap(self.epoch_image, fig)
            plt.close(fig)

    def _set_pixmap(self, label, fig):
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor(), edgecolor='none')
        buf.seek(0)
        img = QImage()
        if img.loadFromData(buf.read(), "PNG"):
            label.setPixmap(QPixmap.fromImage(img).scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            label.setText("图片加载失败")
        buf.close()


# ---------------------------------------------------------------------------
# 工作线程
# ---------------------------------------------------------------------------

class PipelineWorker(QThread):
    """后台执行完整流水线（提取帧 → 位姿 → 高斯 → 训练 → 导出）。"""

    log_signal = Signal(str)
    progress_signal = Signal(int, str)
    finished_signal = Signal(bool, str)
    frame_paths_signal = Signal(list)
    loss_signal = Signal(dict)
    render_config_signal = Signal(object)

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self._running = True
        self._stop_event = threading.Event()
        self._current_epoch = 0
        self._current_epoch_frame_losses = []
        self._all_epoch_losses = []

    def stop(self):
        self._running = False
        self._stop_event.set()

    def _log(self, msg):
        if self._running:
            self.log_signal.emit(msg)

    def _set_progress(self, pct, msg):
        if self._running:
            self.progress_signal.emit(pct, msg)

    def _emit_frame_loss(self, epoch, index, loss):
        if not self._running:
            return
        self._current_epoch = epoch
        self._current_epoch_frame_losses.append((epoch, index, float(loss)))
        self.loss_signal.emit({"type": "frame", "data": list(self._current_epoch_frame_losses)})

    def _emit_epoch_loss(self, epoch, avg_loss):
        if not self._running:
            return
        self._all_epoch_losses.append((epoch, float(avg_loss)))
        self.loss_signal.emit({"type": "epoch", "data": list(self._all_epoch_losses)})

    def run(self):
        try:
            self._run_pipeline()
        except Exception as e:
            import traceback
            self._log(f"[ERR] {e}")
            self._log(traceback.format_exc())
            self.finished_signal.emit(False, str(e))

    def _run_pipeline(self):
        c = self.config
        workdir = Path(c["workdir"])
        frame_dir = workdir / "frames"
        poses_dir = workdir / "poses"
        input_mode = c.get("input_mode") or (
            "images" if c.get("images_dir") else "video"
        )
        is_images = input_mode == "images"

        # ---- 缓存存在性判定 ----
        # has_poses 必须同时具备 intrinsics / poses / sparse_points 三件套，
        # 否则下游会读到不完整的旧结果。
        has_frames = (
            (workdir / "frame_paths.txt").exists()
            and frame_dir.exists()
            and any(frame_dir.iterdir())
        )
        has_poses = (
            (workdir / "intrinsics.npy").exists()
            and (workdir / "poses.npy").exists()
            and (workdir / "sparse_points.npy").exists()
        )
        has_gaussians = (workdir / "gaussian_params.npz").exists()
        has_training_state = (workdir / "training_state.pt").exists()
        can_resume = has_frames and has_poses and has_gaussians

        # 步骤 1：提取视频帧 / 整理图片集
        if is_images:
            self._log("[1/5] 正在整理图片集帧...")
            self._set_progress(0, "正在整理图片集...")
        else:
            self._log("[1/5] 正在提取视频帧...")
            self._set_progress(0, "正在提取视频帧...")

        import json as _json
        meta_path = workdir / "frame_meta.json"

        if is_images:
            _input_meta = build_frame_meta(
                images_dir=c["images_dir"],
                scale=c["scale"],
                max_frames=c["max_frames"],
                feature_type=c.get("feature_type", "orb"),
            )
        else:
            _input_meta = build_frame_meta(
                video_path=c["video"],
                scale=c["scale"],
                fps=c["fps"],
                sampling_mode=c["sampling_mode"],
                min_frames=c["min_frames"],
                max_frames=c["max_frames"],
                feature_type=c.get("feature_type", "orb"),
            )

        if has_frames and meta_path.exists():
            try:
                _old_meta = _json.loads(meta_path.read_text())
            except Exception:
                _old_meta = {}

            _mismatch_reasons = compare_frame_meta(_old_meta, _input_meta)
            if _mismatch_reasons:
                self._log(
                    f"  [WARN] 输入参数变化（{'; '.join(_mismatch_reasons)}），"
                    f"重新准备帧并作废下游缓存（位姿 / 高斯 / 检查点）"
                )
                has_frames = False
                has_poses = False
                has_gaussians = False
                has_training_state = False
                can_resume = False
                # 与输入强绑定的文件全部作废，避免误用
                for _stale in (
                    workdir / "training_state.pt",
                    workdir / "best_training_state.pt",
                    workdir / "gaussian_params.npz",
                    workdir / "intrinsics.npy",
                    workdir / "poses.npy",
                    workdir / "sparse_points.npy",
                    workdir / "sparse_points.ply",
                ):
                    try:
                        if _stale.exists():
                            _stale.unlink()
                            self._log(f"  [INFO] 已删除过期文件 {_stale.name}")
                    except OSError as _e:
                        self._log(f"  [WARN] 无法删除过期文件 {_stale.name}: {_e}")
        elif has_frames:
            self._log("  提示: 复用旧帧（无 frame_meta.json，未校验提取参数）")

        if has_frames:
            frame_paths = [p.strip() for p in (workdir / "frame_paths.txt").read_text().splitlines()]
            self._log(f"  已加载 {len(frame_paths)} 帧（跳过帧准备）")
        else:
            if is_images:
                try:
                    frame_paths = prepare_image_frames(
                        image_dir=c["images_dir"],
                        output_dir=str(frame_dir),
                        scale=c["scale"],
                        max_frames=c["max_frames"],
                    )
                except (ValueError, OSError) as e:
                    self._log(f"  [ERR] 图片集准备失败: {e}")
                    self.finished_signal.emit(False, f"图片集准备失败: {e}")
                    return
                self._log(f"  已从图片集准备 {len(frame_paths)} 帧")
            else:
                smart_sampling = c["sampling_mode"] != "uniform"
                two_stage = c["sampling_mode"] == "two-stage"

                frame_paths = extract_frames(
                    video_path=c["video"],
                    output_dir=str(frame_dir),
                    fps=c["fps"],
                    scale=c["scale"],
                    min_frames=c["min_frames"],
                    max_frames=c["max_frames"],
                    smart_sampling=smart_sampling,
                    two_stage=two_stage,
                    poses_output_dir=str(poses_dir / "coarse_poses") if two_stage else None,
                    optical_flow_method="farneback",
                    feature_type=c.get("feature_type", "orb"),
                )
                self._log(f"  已提取 {len(frame_paths)} 帧")
            (workdir / "frame_paths.txt").write_text("\n".join(frame_paths))
            meta_path.write_text(_json.dumps(_input_meta))

        # 位姿估计参数变化时作废位姿 / 高斯 / 检查点缓存（帧本身仍可复用）
        _sfm_meta = build_sfm_meta(
            pose_estimator=c.get("pose_estimator", "opencv"),
            feature_type=c.get("feature_type", "orb"),
            use_focal_guess=bool(c.get("use_focal_guess", False)),
            enable_loop=bool(c.get("enable_loop", True)),
            enable_pgo=bool(c.get("enable_pgo", True)),
            enable_global_matching=bool(c.get("enable_global_matching", False)),
            self_calibrate=bool(c.get("self_calibrate", True)),
            self_calib_iter=bool(c.get("self_calib_iter", False)),
            rot_edge_weight=c.get("rot_edge_weight", None),
            pose_outlier_deg=c.get("pose_outlier_deg", None),
            ba_threads=int(c.get("ba_threads", 1)),
            feat_workers=c.get("feat_workers", None),
            use_accel=bool(c.get("use_accel", True)),
            pnp_probe=bool(c.get("pnp_probe", False)),
        )
        _sfm_meta_path = workdir / "sfm_meta.json"
        _old_sfm_meta = None
        if _sfm_meta_path.exists():
            try:
                _old_sfm_meta = _json.loads(_sfm_meta_path.read_text())
            except Exception:
                _old_sfm_meta = {}
        _sfm_reasons = compare_sfm_meta(_old_sfm_meta, _sfm_meta)
        if _sfm_reasons:
            self._log(
                f"  [WARN] SfM 参数变化（{'; '.join(_sfm_reasons)}），"
                "作废下游缓存（位姿 / 高斯 / 检查点）"
            )
            has_poses = False
            has_gaussians = False
            has_training_state = False
            can_resume = False
            for _stale in (
                workdir / "intrinsics.npy",
                workdir / "poses.npy",
                workdir / "sparse_points.npy",
                workdir / "sparse_points.ply",
                workdir / "gaussian_params.npz",
                workdir / "training_state.pt",
                workdir / "best_training_state.pt",
            ):
                try:
                    if _stale.exists():
                        _stale.unlink()
                        self._log(f"  [INFO] 已删除过期文件 {_stale.name}")
                except OSError as _e:
                    self._log(f"  [WARN] 无法删除过期文件 {_stale.name}: {_e}")
        _sfm_meta_path.write_text(_json.dumps(_sfm_meta, ensure_ascii=False))

        self.frame_paths_signal.emit(frame_paths)

        self._set_progress(10, f"{len(frame_paths)} 帧就绪")

        # ---- 帧容器：按估算内存选 preload / LRU ----
        def _estimate_frame_mb(paths):
            """粗略估算单帧 RGB uint8 占用（MB），与 LazyFrames 缓存单位一致。"""
            try:
                img = cv2.imread(paths[0], cv2.IMREAD_COLOR)
                if img is None:
                    return 6.0  # 1080p RGB uint8 估算
                return img.shape[0] * img.shape[1] * 3 / (1024 ** 2)
            except Exception:
                return 6.0

        _per_frame_mb = _estimate_frame_mb(frame_paths)
        _total_mb = _per_frame_mb * len(frame_paths)
        if _total_mb > 4096:
            _cache_n = min(512, max(128, len(frame_paths) // 2))
            frames = LazyFrames(frame_paths, preload=False, cache_size=_cache_n)
            self._log(f"  [WARN] 帧缓存约 {_total_mb:.0f}MB > 4GB，启用 LRU 滑窗（{_cache_n} 帧上限）")
        else:
            frames = LazyFrames(frame_paths, preload=True)
            self._log(f"  帧缓存：全量预加载（约 {_total_mb:.0f}MB）")

        h, w = frames[0].shape[:2]
        self._log(f"  分辨率: {w}x{h}")

        # 步骤 2：估计位姿
        self._log("\n[2/5] 正在估算相机位姿...")
        self._set_progress(20, "正在估算相机位姿...")

        sfm_result = None

        if has_poses:
            K = np.load(workdir / "intrinsics.npy")
            poses_data = np.load(workdir / "poses.npy")
            sparse_points = np.load(workdir / "sparse_points.npy")

            poses = []
            for p in poses_data:
                if np.isnan(p).any():
                    poses.append(None)
                else:
                    poses.append(CameraPose(R=p[:3, :3].copy(), t=p[:3, 3].copy()))

            # 与 frame_paths 对齐：多截断、少补 None，避免 NaN 位姿进入 Trainer
            if len(poses) > len(frame_paths):
                poses = poses[:len(frame_paths)]
            while len(poses) < len(frame_paths):
                poses.append(None)

            n_loaded_valid = sum(1 for p in poses if p is not None)
            self._log(
                f"  已加载位姿缓存：{len(poses)} 帧（有效 {n_loaded_valid}），跳过估算"
            )
        else:
            focal_guess = None
            if c.get("use_focal_guess"):
                focal_guess = float(max(w, h))
                fov_deg = 2.0 * np.degrees(np.arctan(max(w, h) / (2.0 * focal_guess)))
                axis = "水平" if w >= h else "垂直"
                self._log(f"  初始焦距猜测: {focal_guess:.1f}px（约 {fov_deg:.0f}° {axis} FOV）")

            if c["pose_estimator"] == "colmap":
                try:
                    from colmap_poses import estimate_poses_with_colmap
                    self._log("  使用 COLMAP 进行位姿估算...")
                    intrinsics, poses, sparse_points = estimate_poses_with_colmap(
                        frame_paths, str(workdir)
                    )
                    K = intrinsics.K
                except (ImportError, RuntimeError) as e:
                    self._log(f"  [ERROR] COLMAP 失败: {e}")
                    self.finished_signal.emit(False, f"COLMAP 失败: {e}")
                    return
            else:
                feature_type = c.get("feature_type", "orb")
                if feature_type == "rootsift":
                    label = "RootSIFT（实验）+E+EM-BA"
                elif feature_type == "sift":
                    label = "SIFT+E+EM-BA"
                else:
                    label = "ORB+E+EM-BA"
                self._log(f"  使用 {label} 进行位姿估算...")
                try:
                    sfm_result = estimate_poses(
                        frame_paths,
                        min_inliers=25,
                        feature_type=feature_type,
                        focal_guess=focal_guess,
                        aspect_ratio=1.0,
                        # 回环 / PGO 与新 SfM 参数
                        enable_loop=c.get("enable_loop", True),
                        enable_pgo=c.get("enable_pgo", True),
                        enable_global_matching=bool(c.get("enable_global_matching", False)),
                        self_calibrate=bool(c.get("self_calibrate", True)),
                        self_calib_iter=bool(c.get("self_calib_iter", False)),
                        rot_edge_weight=c.get("rot_edge_weight", None),
                        pose_outlier_deg=c.get("pose_outlier_deg", None),
                        ba_threads=int(c.get("ba_threads", 1)),
                        feat_workers=c.get("feat_workers", None),
                        use_accel=bool(c.get("use_accel", True)),
                        pnp_probe=bool(c.get("pnp_probe", False)),
                    )
                    K = sfm_result.intrinsics.K
                    poses = sfm_result.poses
                    sparse_points = sfm_result.xyz
                except (RuntimeError, ValueError, FileNotFoundError, OSError) as e:
                    self._log(f"  [ERROR] 位姿估算失败: {e}")
                    self._log("  建议改用 COLMAP（--pose-estimator colmap），或更换素材（提高平移、减少纯旋转、增加纹理）。")
                    self.finished_signal.emit(False, f"位姿估算失败: {e}")
                    return

                if sfm_result.frame_status is not None:
                    from collections import Counter as _Counter
                    _st = _Counter(sfm_result.frame_status)
                    self._log(f"  SfM 帧状态: {dict(_st)}")
                    self._log(f"  SfM 关键帧: {len(sfm_result.keyframes)} / {len(frame_paths)}")
                    self._log(f"  SfM 回环: {len(sfm_result.loop_closures)} 处")
                    _n_lost = _st.get(FrameStatus.LOST, 0) + _st.get(FrameStatus.INVALID, 0)
                    if _n_lost > len(frame_paths) * 0.3:
                        self._log(
                            f"  [WARN] 超过 30% 的帧丢失/无效（{_n_lost} / {len(frame_paths)}），"
                            f"建议改用 COLMAP 或更换素材。"
                        )

            np.save(workdir / "intrinsics.npy", K)
            poses_arr = np.full((len(poses), 4, 4), np.nan, dtype=np.float32)
            for i, p in enumerate(poses):
                if p is not None:
                    poses_arr[i] = p.RT
            np.save(workdir / "poses.npy", poses_arr)

            # 空点云也写盘：has_poses 依赖此文件存在
            if sparse_points is None:
                sparse_points = np.zeros((0, 3), dtype=np.float32)
            np.save(workdir / "sparse_points.npy", sparse_points)

        while len(poses) < len(frame_paths):
            poses.append(None)
        if sfm_result is not None and sfm_result.frame_status is not None:
            _statuses = sfm_result.frame_status
            valid_count = sum(
                1 for _i, _p in enumerate(poses)
                if _p is not None and _i < len(_statuses)
                and _statuses[_i] not in (FrameStatus.LOST, FrameStatus.INVALID)
            )
        else:
            valid_count = sum(1 for p in poses if p is not None)
        self._log(f"  {valid_count} 个有效位姿 (共 {len(frame_paths)} 帧)")

        if valid_count < 3:
            self._log("  [ERR] 有效位姿太少，请检查输入素材（视频/图片集）质量")
            self.finished_signal.emit(False, "有效位姿过少")
            return

        # 步骤 3：初始化高斯
        self._log("\n[3/5] 正在初始化3D高斯...")
        self._set_progress(35, "正在初始化高斯...")

        gauss_init = None
        gauss_init_file = workdir / "gaussian_params.npz"
        if has_gaussians:
            try:
                params = dict(np.load(gauss_init_file))
                required = ("positions", "scales", "opacities", "sh_coeffs", "rotations")
                missing = [k for k in required if k not in params]
                if missing:
                    self._log(f"  [WARN] gaussian_params.npz 缺少键 {missing}，重新初始化")
                    has_gaussians = False
                else:
                    n_loaded = int(params["positions"].shape[0])
                    if n_loaded == 0:
                        # 早期版本可能写入空 npz，加载它会直接训练出空 PLY
                        self._log("  [WARN] gaussian_params.npz 为空（0 个高斯），删除并重新初始化")
                        try:
                            gauss_init_file.unlink()
                        except OSError as e:
                            self._log(f"  [WARN] 删除空 npz 失败: {e}")
                        has_gaussians = False
                        can_resume = False
                    else:
                        gauss_init = {k: params[k] for k in required}
                        self._log(f"  已加载 {n_loaded} 个高斯（跳过初始化）")
            except Exception as e:
                self._log(f"  [WARN] 读取 gaussian_params.npz 失败: {e}，重新初始化")
                has_gaussians = False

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
                self._log(f"  复用 SfM 内建颜色（{len(colors)} 点，无需重采样）")
            else:
                class _I:
                    pass
                _i = _I()
                _i.K = K
                colors, counts = sample_point_colors(sparse_points, poses, frames, _i)
                self._log(f"  从帧重采样颜色（{len(colors)} 点）")

            gauss_init = initialize_gaussians(sparse_points, colors, counts)

            num_gs = int(gauss_init["positions"].shape[0])
            if num_gs == 0:
                # 0 高斯会训练出无意义的空 PLY，直接退出
                self._log(
                    f"  [ERROR] 初始化高斯数为 0：sparse_points={len(sparse_points)}，"
                    f"colors={len(colors)}。"
                )
                self._log(
                    "  可能原因：SfM 未产出有效点云，或点云被全部剔除。"
                    "请检查输入素材质量，或改用 COLMAP 后端。"
                )
                self.finished_signal.emit(False, "初始化高斯数为 0")
                return

            np.savez(gauss_init_file, **gauss_init)

            if sfm_result is not None and sfm_result.keyframes:
                self._log(f"  SfM 关键帧: {len(sfm_result.keyframes)} / {len(frame_paths)}")

        num_gs = gauss_init["positions"].shape[0]
        self._log(f"  共 {num_gs} 个高斯")
        self._set_progress(40, f"{num_gs} 个高斯就绪")

        # 步骤 4：训练
        self._log(f"\n[4/5] 正在训练 ({c['device']}，{c['num_epochs']} 轮)...")
        self._set_progress(45, "正在训练...")

        # 由 GUI 后端选择器决定调用 NVRTC 或 PyTorch，并按对应模块重新推导参数
        backend, auto_cfg = _select_backend_and_config(c["device"], w, h)
        gaussians = backend.Gaussian3D()
        gaussians.initialize_from_dict(gauss_init, device=c["device"])

        render_config = c["render_config"]
        auto_cap = int(auto_cfg.max_gaussians)
        auto_mode = bool(c.get("max_gaussians_auto", False))
        if auto_mode:
            # 以实际准备好的帧尺寸为准重新计算自动档位
            render_config = auto_cfg
        else:
            requested_max = int(render_config.max_gaussians)
            eff_max = min(requested_max, auto_cap)
            render_config = replace(auto_cfg, max_gaussians=eff_max)
            if eff_max != requested_max:
                self._log(
                    f"  [WARN] 手动高斯上限 {format_count_4(requested_max)} 超过实际帧分辨率自动上限 "
                    f"{format_count_4(auto_cap)}，已按自动上限处理"
                )
        chunk_desc = (
            "" if render_config.source == "cuda-nvrtc"
            else f"raster_chunk={render_config.raster_chunk} "
        )
        self._log(
            f"  渲染配置：{chunk_desc}radius_max={render_config.radius_max} "
            f"max_gaussians={format_count_4(render_config.max_gaussians)} "
            f"({render_config.source}, {render_config.hardware_gb:.1f}GB, 帧 {w}x{h})"
        )
        self.render_config_signal.emit({
            "config": render_config, "auto_cap": auto_cap, "is_auto": auto_mode,
            "width": int(w), "height": int(h),
        })

        rasterizer = backend.make_rasterizer(w, h, render_config)
        trainer = backend.Trainer(
            gaussians=gaussians,
            K=K,
            image_width=w,
            image_height=h,
            device=c["device"],
            rasterizer=rasterizer,
            sh_degree=c["sh_degree"],
            random_background=c["random_background"],
            train_focal=c["train_focal"],
            render_config=render_config,
            sh_warmup_steps=c["sh_warmup_steps"],
            ssim_warmup_steps=c["ssim_warmup_steps"],
            ssim_weight_max=c["ssim_weight_max"],
            use_amp=c.get("amp", False),
        )

        # LOST / INVALID 帧不喂给训练
        if sfm_result is not None and sfm_result.frame_status is not None:
            _statuses = sfm_result.frame_status
            train_poses = []
            _n_lost = 0
            for _i in range(len(frame_paths)):
                _p = poses[_i] if _i < len(poses) else None
                _st = _statuses[_i] if _i < len(_statuses) else None
                if _p is None or _st in (FrameStatus.LOST, FrameStatus.INVALID):
                    train_poses.append(None)
                    _n_lost += 1
                else:
                    train_poses.append(_p.RT.astype(np.float32))
            if _n_lost > 0:
                self._log(f"  训练位姿过滤：跳过 {_n_lost}/{len(frame_paths)} 帧（LOST / INVALID）")
        else:
            train_poses = [p.RT.astype(np.float32) if p is not None else None for p in poses]

        start_epoch = 1
        start_frame = 0
        pt_ckpt = str(workdir / "training_state.pt")
        best_loss = float("inf")
        training_start = time.time()

        if can_resume and has_training_state:
            try:
                trainer.load_training_state(pt_ckpt, device=c["device"])
                best_loss = trainer.best_loss
                saved = trainer.current_step
                n_valid = sum(1 for p in poses if p is not None)
                resumed_epoch = max(1, saved // max(n_valid, 1) + 1)
                start_frame = (trainer.last_frame_index + 1) if (n_valid > 0 and saved % n_valid != 0) else 0
                self._log(f"  已恢复训练状态: {saved} 帧已训练，从第 {resumed_epoch} 轮继续"
                          + (f"，续帧 {start_frame}" if start_frame > 0 else ""))
                start_epoch = resumed_epoch
            except Exception as e:
                self._log(f"  [WARN] 加载检查点失败: {e}，从头开始")

        try:
            for epoch in range(start_epoch, c["num_epochs"] + 1):
                if not self._running or self._stop_event.is_set():
                    self._log("  用户已取消训练")
                    trainer.save_training_state(pt_ckpt)
                    self.finished_signal.emit(False, "已取消")
                    return

                def _prog(fi, tot, loss):
                    self._log(f"[{epoch}/{c['num_epochs']}] 帧 {fi}/{tot} | 损失: {loss:.6f}")
                    pct = 50 + int((epoch - start_epoch) / max(1, c["num_epochs"] - start_epoch) * 40)
                    pct += min(10, int(fi / max(1, tot) * 10))
                    self.progress_signal.emit(min(pct, 94), f"帧 {fi}/{tot} | 损失: {loss:.6f}")
                    self._emit_frame_loss(epoch, fi, loss)

                try:
                    avg_loss = trainer.train_epoch(
                        frames_iter=frames,
                        camera_poses=train_poses,
                        stop_event=self._stop_event,
                        progress_callback=_prog,
                        loss_threshold=1.0,
                        checkpoint_path=pt_ckpt,
                        start_frame=start_frame,
                    )
                    start_frame = 0
                except backend.LossDivergenceError as e:
                    self._log(f"\n  [LOSS DIVERGENCE] {e}")
                    trainer.save_training_state(pt_ckpt)
                    self.finished_signal.emit(False, "损失发散")
                    return
                except KeyboardInterrupt:
                    self._log("\n  [STOP] 训练已中断，正在保存检查点...")
                    trainer.save_training_state(pt_ckpt)
                    self.finished_signal.emit(False, "已取消")
                    return
                except torch.cuda.OutOfMemoryError:
                    # 显存不足：降低上限、加大修剪、重新训练当前轮
                    self._log(f"\n  [OOM] CUDA 显存不足")
                    self._log("  尝试降低高斯上限并修剪...")
                    current_n = trainer.gaussians.num_gaussians
                    cur_max = int(trainer.adaptive_density.max_gaussians)
                    new_max = max(10000, cur_max // 2)
                    if new_max >= cur_max:
                        new_max = max(10000, cur_max - 1) if cur_max > 10000 else cur_max
                    trainer.adaptive_density.max_gaussians = new_max
                    trainer.render_config = replace(trainer.render_config, max_gaussians=new_max)
                    trainer.adaptive_density.min_opacity = 0.05
                    n_pruned = trainer.adaptive_density.prune(enforce_cap=True)
                    trainer.adaptive_density._cadence = 0
                    trainer._oom_reduced_max_gaussians = int(new_max)
                    self._log(f"  已修剪 {n_pruned} 个高斯，当前 {current_n - n_pruned} 个，新上限 {format_count_4(new_max)}")
                    self.render_config_signal.emit({
                        "config": trainer.render_config, "auto_cap": auto_cap,
                        "is_auto": False, "width": int(w), "height": int(h), "oom": True,
                    })
                    trainer.save_training_state(pt_ckpt)

                    self._log("  重新开始当前轮次训练...")
                    try:
                        avg_loss = trainer.train_epoch(
                            frames_iter=frames,
                            camera_poses=train_poses,
                            stop_event=self._stop_event,
                            progress_callback=_prog,
                            loss_threshold=1.0,
                            checkpoint_path=pt_ckpt,
                            start_frame=0,
                        )
                        start_frame = 0
                    except Exception as e2:
                        if getattr(trainer.render_config, "source", "") != "cuda-nvrtc":
                            self._log(f"  OOM 恢复后仍失败: {e2}")
                            trainer.save_training_state(pt_ckpt)
                            self.finished_signal.emit(False, f"OOM 恢复失败: {e2}")
                            return
                        self._log(f"  NVRTC 执行失败（{e2}），回退 PyTorch 逐像素后端...")
                        cfg_fb = _switch_trainer_to_pytorch(trainer, c["device"], w, h)
                        auto_cap = int(cfg_fb.max_gaussians)
                        self.render_config_signal.emit({
                            "config": cfg_fb, "auto_cap": auto_cap,
                            "is_auto": False, "width": int(w), "height": int(h),
                            "fallback": True,
                        })
                        try:
                            avg_loss = trainer.train_epoch(
                                frames_iter=frames,
                                camera_poses=train_poses,
                                stop_event=self._stop_event,
                                progress_callback=_prog,
                                loss_threshold=1.0,
                                checkpoint_path=pt_ckpt,
                                start_frame=0,
                            )
                            start_frame = 0
                        except Exception as e3:
                            self._log(f"  回退 PyTorch 后仍失败: {e3}")
                            trainer.save_training_state(pt_ckpt)
                            self.finished_signal.emit(False, f"回退失败: {e3}")
                            return
                except Exception as e:
                    if getattr(trainer.render_config, "source", "") != "cuda-nvrtc":
                        self._log(f"\n  [ERROR] 训练过程中发生异常: {e}")
                        trainer.save_training_state(pt_ckpt)
                        self.finished_signal.emit(False, str(e))
                        return
                    self._log(f"\n  [WARN] NVRTC 执行失败（{e}），回退 PyTorch 逐像素后端")
                    cfg_fb = _switch_trainer_to_pytorch(trainer, c["device"], w, h)
                    auto_cap = int(cfg_fb.max_gaussians)
                    self.render_config_signal.emit({
                        "config": cfg_fb, "auto_cap": auto_cap,
                        "is_auto": False, "width": int(w), "height": int(h),
                        "fallback": True,
                    })
                    try:
                        avg_loss = trainer.train_epoch(
                            frames_iter=frames,
                            camera_poses=train_poses,
                            stop_event=self._stop_event,
                            progress_callback=_prog,
                            loss_threshold=1.0,
                            checkpoint_path=pt_ckpt,
                            start_frame=0,
                        )
                        start_frame = 0
                    except Exception as e2:
                        self._log(f"  回退 PyTorch 后仍失败: {e2}")
                        trainer.save_training_state(pt_ckpt)
                        self.finished_signal.emit(False, f"回退失败: {e2}")
                        return

                self._emit_epoch_loss(epoch, avg_loss)
                self._current_epoch_frame_losses = []

                elapsed = time.time() - training_start
                current_gs = trainer.gaussians.num_gaussians
                self._log(f"  轮次 {epoch:>5d}/{c['num_epochs']} | 损失: {avg_loss:.6f} | 耗时: {format_duration(elapsed)} | 高斯数: {current_gs}")

                if avg_loss < best_loss:
                    best_loss = avg_loss
                    trainer.save_training_state(str(workdir / "best_training_state.pt"))

                pct = 45 + int((epoch - start_epoch + 1) / max(1, c["num_epochs"] - start_epoch + 1) * 50)
                self._set_progress(min(pct, 95), f"训练轮次 {epoch}/{c['num_epochs']}")

        except KeyboardInterrupt:
            self._log("\n  [STOP] 用户中断（外层），保存检查点...")
            trainer.save_training_state(pt_ckpt)
            self.finished_signal.emit(False, "已取消")
            return
        except Exception as e:
            self._log(f"\n  [ERROR] 训练过程中发生异常: {e}")
            trainer.save_training_state(pt_ckpt)
            self.finished_signal.emit(False, str(e))
            return

        self._log(f"\n  训练完成。最佳损失: {best_loss:.6f}")
        self._set_progress(95, "训练完成")

        # 步骤 5：导出
        self._log("\n[5/5] 正在导出 PLY...")
        self._set_progress(98, "正在导出...")

        export_training_checkpoint(trainer, c["output"], sh_degree=c["sh_degree"])

        self._log(f"\n完成！输出: {os.path.abspath(c['output'])}")
        self._set_progress(100, "完成！")
        self.finished_signal.emit(True, "成功")


# ---------------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    """左侧参数栏 + 右侧多标签页（帧预览 / 日志 / 损失曲线）。"""

    def __init__(self):
        super().__init__()
        app = QApplication.instance()
        if app is not None and not isinstance(app.style(), AppStyle):
            app.setStyle(AppStyle())
        self.worker = None
        self.setWindowTitle("3D 高斯泼溅重建")
        self.resize(1300, 820)
        self._preview_paths = []
        self._preview_page = 0
        self._preview_per_page = 24
        self._preview_cols = 3
        self._preview_rows = 8
        self._resize_timer = None
        self._current_render_cfg = None
        self._auto_max_gaussians = None
        self._render_cfg_cache: Dict[Any, Any] = {}
        self._build_ui()
        self._install_scrollbar_hover()
        self._apply_theme()

    def _build_ui(self):
        central = QWidget()
        central.setObjectName("centralRoot")
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setSpacing(0)
        main_layout.setContentsMargins(0, 0, 0, 0)

        sidebar = RoundedCard()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(440)
        sidebar.setStyleSheet(
            f"#sidebar {{ background-color: {C['bg_sidebar']}; "
            f"border: none; border-right: 1px solid {C['border']}; border-radius: 0; }}"
        )
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(0)

        header_widget = QWidget()
        header_layout = QVBoxLayout(header_widget)
        header_layout.setContentsMargins(22, 22, 22, 0)
        header_layout.setSpacing(SPACING_2)

        self.title_label = StyledLabel("3D Gaussian Splatting", font_size=18, bold=True, color=C["title"])
        header_layout.addWidget(self.title_label)
        header_layout.addWidget(StyledLabel("3D高斯泼溅点云重建", font_size=11, color=C["text_secondary"]))

        sr = QHBoxLayout()
        self.status_dot = StatusDot("idle")
        self.status_text = StyledLabel("就绪", font_size=10, color=C["text_muted"])
        sr.addWidget(self.status_dot)
        sr.addWidget(self.status_text)
        sr.addStretch()
        header_layout.addLayout(sr)

        sep_top = QFrame()
        sep_top.setFixedHeight(1)
        sep_top.setStyleSheet(f"QFrame {{ background-color: {C['border_light']}; border: none; margin: 8px 0; }}")
        header_layout.addWidget(sep_top)
        sidebar_layout.addWidget(header_widget)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        scroll.verticalScrollBar().setStyleSheet(_scrollbar_qss())

        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(22, 16, 22, 22)
        scroll_layout.setSpacing(SPACING_5)

        self._add_input_section(scroll_layout)
        self._add_param_section(scroll_layout)

        # 开始/停止按钮与进度条位于参数卡片下方、随内容滚动（需滚动到侧栏底部才可见）。
        footer = QWidget()
        fl = QVBoxLayout(footer)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(SPACING_3)

        sep2 = QFrame()
        sep2.setFixedHeight(1)
        sep2.setStyleSheet(f"QFrame {{ background-color: {C['border_light']}; border: none; }}")
        fl.addWidget(sep2)

        btn_area = QWidget()
        bl = QVBoxLayout(btn_area)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(SPACING_3)

        self.start_btn = SuccessButton("▶ 开始重建")
        self.start_btn.setFixedHeight(46)
        self.start_btn.clicked.connect(self._on_start)
        bl.addWidget(self.start_btn)

        self.stop_btn = DangerButton("■ 停止")
        self.stop_btn.setFixedHeight(46)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop)
        bl.addWidget(self.stop_btn)
        fl.addWidget(btn_area)

        prog_area = QWidget()
        pl = QVBoxLayout(prog_area)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(SPACING_2)
        self.progress_label = StyledLabel("就绪", font_size=10, color=C["text_muted"])
        self.progress_bar = ThinProgressBar()
        pl.addWidget(self.progress_label)
        pl.addWidget(self.progress_bar)
        fl.addWidget(prog_area)

        scroll_layout.addWidget(footer)
        scroll_layout.addStretch()

        scroll.setWidget(scroll_content)
        sidebar_layout.addWidget(scroll, stretch=1)
        main_layout.addWidget(sidebar)

        ma = QWidget()
        rl = QVBoxLayout(ma)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)

        tab_bar = QWidget()
        tbl = QHBoxLayout(tab_bar)
        tbl.setContentsMargins(22, 14, 22, 0)

        self.tab_btn_preview = StyledButton("帧预览", C["bg_panel"], C["border"], RADIUS_INPUT, 12)
        self.tab_btn_preview.setObjectName("tabBtnActive")
        self.tab_btn_preview.setStyleSheet("")
        self.tab_btn_preview.clicked.connect(lambda: self._switch_tab(0))

        self.tab_btn_logs = StyledButton("运行日志", C["bg_panel"], C["border"], RADIUS_INPUT, 12)
        self.tab_btn_logs.setObjectName("tabBtnInactive")
        self.tab_btn_logs.setStyleSheet("")
        self.tab_btn_logs.clicked.connect(lambda: self._switch_tab(1))

        self.tab_btn_loss = StyledButton("损失曲线", C["bg_panel"], C["border"], RADIUS_INPUT, 12)
        self.tab_btn_loss.setObjectName("tabBtnInactive")
        self.tab_btn_loss.setStyleSheet("")
        self.tab_btn_loss.clicked.connect(lambda: self._switch_tab(2))

        tab_pill = QFrame()
        tab_pill.setObjectName("tabPill")
        tab_pill.setAttribute(Qt.WA_StyledBackground, True)
        pill_layout = QHBoxLayout(tab_pill)
        pill_layout.setContentsMargins(4, 4, 4, 4)
        pill_layout.setSpacing(SPACING_1)
        pill_layout.addWidget(self.tab_btn_preview)
        pill_layout.addWidget(self.tab_btn_logs)
        pill_layout.addWidget(self.tab_btn_loss)

        tbl.addWidget(tab_pill)
        tbl.addStretch()
        rl.addWidget(tab_bar)

        ts = QFrame()
        ts.setFixedHeight(1)
        ts.setStyleSheet(f"QFrame {{ background-color: {C['border_light']}; border: none; }}")
        rl.addWidget(ts)

        self.stacked = QStackedWidget()
        self.stacked.setStyleSheet("background-color: transparent; border: none;")

        preview_page = QWidget()
        ppl = QVBoxLayout(preview_page)
        ppl.setContentsMargins(22, 18, 22, 18)
        ppl.setSpacing(SPACING_3)
        self.preview_widget = PreviewImage()
        ppl.addWidget(self.preview_widget, alignment=Qt.AlignCenter)

        self.thumb_scroll = QScrollArea()
        self.thumb_scroll.setWidgetResizable(True)
        self.thumb_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.thumb_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.thumb_scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        self.thumb_inner = QWidget()
        self.thumb_layout = QVBoxLayout(self.thumb_inner)
        self.thumb_layout.setAlignment(Qt.AlignCenter)
        self.thumb_layout.setSpacing(SPACING_2)
        self.thumb_layout.setContentsMargins(0, 0, 0, 0)
        self.thumb_scroll.setWidget(self.thumb_inner)
        ppl.addWidget(self.thumb_scroll)

        pager = QHBoxLayout()
        pager.setSpacing(SPACING_3)
        pager.setAlignment(Qt.AlignCenter)

        self.prev_page_btn = StyledButton("◀ 上一页", C["bg_card"], C["border"], RADIUS_INPUT, 11)
        self.prev_page_btn.setFixedWidth(110)
        self.prev_page_btn.clicked.connect(self._preview_prev_page)

        self.page_label = StyledLabel("帧 0-0 / 0", font_size=11, color=C["text_muted"])
        self.page_label.setAlignment(Qt.AlignCenter)

        self.next_page_btn = StyledButton("下一页 ▶", C["bg_card"], C["border"], RADIUS_INPUT, 11)
        self.next_page_btn.setFixedWidth(110)
        self.next_page_btn.clicked.connect(self._preview_next_page)

        pager.addWidget(self.prev_page_btn)
        pager.addWidget(self.page_label)
        pager.addWidget(self.next_page_btn)
        ppl.addLayout(pager)
        self.stacked.addWidget(preview_page)

        log_page = QWidget()
        ll = QVBoxLayout(log_page)
        ll.setContentsMargins(22, 18, 22, 18)
        ll.setSpacing(0)
        self.log_viewer = LogViewer()
        ll.addWidget(self.log_viewer)
        self.stacked.addWidget(log_page)

        self.loss_curve_page = LossCurvePage()
        self.stacked.addWidget(self.loss_curve_page)

        rl.addWidget(self.stacked)
        rl.setStretchFactor(self.stacked, 1)
        main_layout.addWidget(ma, stretch=1)

    def _install_scrollbar_hover(self):
        for sb in self.findChildren(QScrollBar):
            sb.installEventFilter(self)

    def eventFilter(self, obj, event):
        if isinstance(obj, QScrollBar) and event.type() in (QEvent.Enter, QEvent.Leave):
            obj.setProperty("hovered", event.type() == QEvent.Enter)
            obj.style().unpolish(obj)
            obj.style().polish(obj)
            obj.update()
        return super().eventFilter(obj, event)

    @staticmethod
    def _apply_form_label_width(form):
        for row in range(form.rowCount()):
            item = form.itemAt(row, QFormLayout.LabelRole)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.setMinimumWidth(FORM_LABEL_WIDTH)

    def _make_path_row(self, name, default=""):
        edit = QLineEdit(default)
        edit.setStyleSheet(line_edit_qss())
        btn = AccentButton("浏览")
        btn.setFixedWidth(74)
        btn.clicked.connect(lambda _, e=edit: self._browse_file(name, e))
        row = QHBoxLayout()
        row.addWidget(edit)
        row.addWidget(btn)
        row.setSpacing(SPACING_3)
        setattr(self, f"{name}_edit", edit)
        return row

    def _make_step_header(self, title: str) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 12, 0, 0)
        lay.setSpacing(SPACING_2)

        lay.addWidget(StyledLabel(title, font_size=11, bold=True, color=C["accent_text"]))

        line = QFrame()
        line.setFixedHeight(1)
        line.setStyleSheet(f"QFrame {{ background-color: {C['border_light']}; border: none; }}")
        lay.addWidget(line, stretch=1)
        return w

    def _make_form(self) -> QFormLayout:
        form = QFormLayout()
        form.setHorizontalSpacing(SPACING_3)
        form.setVerticalSpacing(10)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFormAlignment(Qt.AlignLeft)
        form.setContentsMargins(0, 0, 0, 0)
        return form

    def _add_input_section(self, parent_layout):
        card = RoundedCard()
        cl = QVBoxLayout(card)
        cl.setContentsMargins(18, 16, 18, 16)
        cl.setSpacing(SPACING_3)
        cl.addWidget(StyledLabel("输入 / 输出 · 开始前设置", font_size=12, bold=True, color=C["title"]))

        form = self._make_form()
        self.input_type_combo = StyledComboBox()
        self.input_type_combo.addItems(["视频文件", "图片集（文件夹）"])
        self.input_type_combo.setCurrentIndex(0)
        self.input_type_combo.setToolTip(
            "视频文件：从视频中按采样策略抽帧；\n"
            "图片集（文件夹）：直接读取文件夹内的图片作为帧序列，按文件名自然排序（img2 在 img10 之前）。"
        )
        form.addRow(
            StyledLabel("输入类型:", font_size=11, color=C["text_secondary"]),
            self.input_type_combo,
        )

        self.video_label = StyledLabel("视频文件:", font_size=11, color=C["text_secondary"])
        form.addRow(self.video_label, self._make_path_row("video"))
        form.addRow(StyledLabel("输出文件:", font_size=11, color=C["text_secondary"]), self._make_path_row("output", default="output.ply"))
        form.addRow(StyledLabel("工作目录:", font_size=11, color=C["text_secondary"]), self._make_path_row("workdir", default="./workdir"))
        self._apply_form_label_width(form)

        cl.addLayout(form)

        self.resume_hint = StyledLabel("", font_size=10, color=C["text_muted"])
        self.resume_hint.setWordWrap(True)
        cl.addWidget(self.resume_hint)

        parent_layout.addWidget(card)

        self.workdir_edit.textChanged.connect(self._refresh_resume_hint)
        self._refresh_resume_hint()

    def _refresh_resume_hint(self):
        wd = self.workdir_edit.text().strip() or "./workdir"
        if Path(wd, "training_state.pt").exists():
            self.resume_hint.setText("✓ 检测到 training_state.pt：将从该目录续训")
            self.resume_hint.setStyleSheet(label_qss(C["success"], 10))
        else:
            self.resume_hint.setText("○ 未检测到检查点：将从头训练")
            self.resume_hint.setStyleSheet(label_qss(C["text_muted"], 10))

    def _add_param_section(self, parent_layout):
        card = RoundedCard()
        cl = QVBoxLayout(card)
        cl.setContentsMargins(18, 16, 18, 16)
        cl.setSpacing(SPACING_3)
        cl.addWidget(StyledLabel("训练参数", font_size=12, bold=True, color=C["title"]))

        self.sampling_combo = StyledComboBox()
        self.sampling_combo.addItems(["均匀采样", "智能采样", "两阶段采样"])
        self.sampling_combo.setCurrentIndex(0)
        self.sampling_combo.setToolTip(
            "仅视频输入生效；图片集模式按文件名自然排序读取图片。"
        )

        self.fps_spin = StyledDoubleSpinBox()
        self.fps_spin.setRange(1, 60)
        self.fps_spin.setValue(15)
        self.fps_spin.setSingleStep(1)
        self.fps_spin.setToolTip("目标采样帧率（仅视频输入生效）。")

        self.scale_spin = StyledDoubleSpinBox()
        self.scale_spin.setRange(0.1, 1.0)
        self.scale_spin.setValue(DEFAULT_VIDEO_SCALE)
        self.scale_spin.setSingleStep(0.05)
        self.scale_spin.setToolTip(
            "画面缩放比例（视频抽帧 / 图片集输入均生效）。\n"
            f"视频模式默认 {DEFAULT_VIDEO_SCALE:g}；图片集模式默认 {DEFAULT_IMAGE_SCALE:g}"
            "（保持原分辨率）。切换输入类型时自动恢复各模式上次设置。"
        )

        self.min_frames_spin = StyledSpinBox()
        self.min_frames_spin.setRange(10, 500)
        self.min_frames_spin.setValue(30)
        self.min_frames_spin.setToolTip("最少提取帧数（仅视频输入生效）。")

        self.max_frames_spin = StyledSpinBox()
        self.max_frames_spin.setRange(10, 500)
        self.max_frames_spin.setValue(200)
        self.max_frames_spin.setToolTip(
            "视频：最多提取帧数；\n"
            "图片集：图片数超过该值时按文件名顺序均匀抽取。"
        )

        self.pose_estimator_combo = StyledComboBox()
        self.pose_estimator_combo.addItems(["OpenCV", "COLMAP"])

        self.feature_type_label = StyledLabel("特征描述子:", font_size=11, color=C["text_secondary"])
        self.feature_type_combo = StyledComboBox()
        self.feature_type_combo.addItems(["ORB（快）", "SIFT（稳）", "RootSIFT（实验）"])
        self.feature_type_combo.setToolTip(
            "ORB：二进制描述子，Hamming 距离匹配，速度快。\n"
            "SIFT：浮点描述子，L2 距离匹配，更稳健但较慢。\n"
            "RootSIFT：归一化 SIFT，当前为实验性选项，暂不推荐使用（匹配较慢）。\n"
            "流程：提取特征 → 最佳初始帧对（E 矩阵）→ PnP 跟踪/重定位 → 局部/全局 BA → 回环 / PGO。"
        )

        self.focal_guess_label = StyledLabel("初始焦距:", font_size=11, color=C["text_secondary"])

        self.focal_guess_cb = QCheckBox("使用初始焦距猜测")
        self.focal_guess_cb.setChecked(True)
        self.focal_guess_cb.setToolTip(
            "以 1.0×图像长边作为初始像素焦距（约 53° 长边方向 FOV）\n"
            "传给位姿估算器，作为 E 矩阵与 PnP 的焦距初值。\n"
            "仅在使用内置 SfM（OpenCV）位姿估算时生效；COLMAP 后端忽略此参数。"
        )

        self.epochs_spin = StyledSpinBox()
        self.epochs_spin.setRange(10, 10000)
        self.epochs_spin.setValue(1000)
        self.epochs_spin.setSingleStep(100)

        self.max_gaussians_spin = StyledSpinBox(formatter=format_count_4)

        self.sh_degree_combo = StyledComboBox()
        self.sh_degree_combo.addItems(["0 — 仅漫反射", "1 — 基础高光", "2 — 增强高光", "3 — 完整视角相关"])
        self.sh_degree_combo.setCurrentIndex(3)

        self.sh_warmup_spin = StyledSpinBox()
        self.sh_warmup_spin.setRange(0, 5000)
        self.sh_warmup_spin.setValue(200)
        self.sh_warmup_spin.setSingleStep(100)

        self.ssim_warmup_spin = StyledSpinBox()
        self.ssim_warmup_spin.setRange(0, 5000)
        self.ssim_warmup_spin.setValue(500)
        self.ssim_warmup_spin.setSingleStep(100)

        self.ssim_weight_spin = StyledDoubleSpinBox()
        self.ssim_weight_spin.setRange(0, 1.0)
        self.ssim_weight_spin.setValue(0.2)
        self.ssim_weight_spin.setSingleStep(0.05)

        self.random_bg_cb = QCheckBox("随机黑白背景")
        self.random_bg_cb.setChecked(True)

        self.train_focal_cb = QCheckBox("自动微调焦距")
        self.train_focal_cb.setChecked(True)

        self.amp_label = StyledLabel("混合精度:", font_size=11, color=C["text_secondary"])

        self.amp_cb = QCheckBox("自动混合精度 (AMP)")
        self.amp_cb.setChecked(False)
        self.amp_cb.setToolTip(
            "启用 PyTorch 自动混合精度（AMP）：在 CUDA 上通过 torch.autocast 让适合的算子自动以 FP16 计算，"
            "并用 GradScaler 处理梯度缩放，以加速并降低显存占用。\n"
            "光栅化器、协方差等数值敏感部分仍会保持 FP32，避免影响训练效果。\n"
            "推荐带 Tensor Core 的 NVIDIA 显卡（Volta 及以后）；"
            "无 Tensor Core 或低端显卡通常收益很小甚至变慢，建议关闭。\n"
            "仅 CUDA 设备可用。"
        )

        self.device_combo = StyledComboBox()
        if torch.cuda.is_available():
            self.device_combo.addItems(["自动", "CPU", "CUDA张量加速"])
            self._device_map = {"自动": "auto", "CPU": "cpu", "CUDA张量加速": "cuda"}
        else:
            self.device_combo.addItems(["自动", "CPU"])
            self._device_map = {"自动": "auto", "CPU": "cpu"}

        self.device_combo.currentTextChanged.connect(self._on_device_changed)

        cl.addWidget(self._make_step_header("帧提取"))
        f1 = self._make_form()
        f1.addRow(StyledLabel("采样模式:", font_size=11, color=C["text_secondary"]), self.sampling_combo)
        f1.addRow(StyledLabel("采样帧率:", font_size=11, color=C["text_secondary"]), self.fps_spin)
        f1.addRow(StyledLabel("画面缩放:", font_size=11, color=C["text_secondary"]), self.scale_spin)
        f1.addRow(StyledLabel("最少帧数:", font_size=11, color=C["text_secondary"]), self.min_frames_spin)
        f1.addRow(StyledLabel("最多帧数:", font_size=11, color=C["text_secondary"]), self.max_frames_spin)
        self._apply_form_label_width(f1)
        cl.addLayout(f1)
        self._frame_form = f1

        self.image_mode_hint = StyledLabel(
            "图片集模式：按文件名自然排序读取文件夹内全部图片（超过“最多帧数”时均匀抽取），"
            "采样模式 / 采样帧率 / 最少帧数不生效；画面缩放默认 1.0。",
            font_size=10, color=C["text_muted"],
        )
        self.image_mode_hint.setWordWrap(True)
        self.image_mode_hint.setVisible(False)
        cl.addWidget(self.image_mode_hint)

        cl.addWidget(self._make_step_header("相机位姿估算"))
        f2 = self._make_form()
        f2.addRow(StyledLabel("位姿估算:", font_size=11, color=C["text_secondary"]), self.pose_estimator_combo)
        f2.addRow(self.feature_type_label, self.feature_type_combo)
        f2.addRow(self.focal_guess_label, self.focal_guess_cb)

        self.loop_cb = QCheckBox("启用回环检测")
        self.loop_cb.setChecked(True)
        self.loop_cb.setToolTip(
            "基于词袋（BoW）+ F/H 几何验证 + PnP RANSAC 检测回环。\n"
            "短序列或纯前向拍摄可关闭以加速，并避免误回环。\n"
            "仅在使用内置 SfM（OpenCV）位姿估算时生效。"
        )
        self.loop_label = StyledLabel("回环检测:", font_size=11, color=C["text_secondary"])

        self.pgo_cb = QCheckBox("启用位姿图优化")
        self.pgo_cb.setChecked(True)
        self.pgo_cb.setToolTip(
            "在全局 BA 之后对关键帧位姿做位姿图优化（Cauchy 鲁棒核）。\n"
            "无回环时收益有限，可关闭以加速。\n"
            "仅在使用内置 SfM（OpenCV）位姿估算时生效。"
        )
        self.pgo_label = StyledLabel("位姿图优化:", font_size=11, color=C["text_secondary"])

        self.self_calib_cb = QCheckBox("启用径向畸变自标定")
        self.self_calib_cb.setChecked(True)
        self.self_calib_cb.setToolTip(
            "无标定输入时在 BA 中估计径向畸变 k1；k1 显著时自动用去畸变特征重跑第二遍。\n"
            "关闭可避免第二遍重建（更快），但畸变较大的素材精度会下降。\n"
            "仅在使用内置 SfM（OpenCV）位姿估算时生效。"
        )
        self.self_calib_label = StyledLabel("畸变自标定:", font_size=11, color=C["text_secondary"])

        self.global_match_cb = QCheckBox("启用全局匹配")
        self.global_match_cb.setChecked(False)
        self.global_match_cb.setToolTip(
            "在回环检测之外增加全局匹配扩展，用于宽基线 / 无序图片集。\n"
            "需要同时启用回环检测；仅在使用内置 SfM（OpenCV）位姿估算时生效。"
        )
        self.global_match_label = StyledLabel("全局匹配:", font_size=11, color=C["text_secondary"])

        self.sfm_accel_cb = QCheckBox("启用 Cython 加速")
        self.sfm_accel_cb.setChecked(True)
        self.sfm_accel_cb.setToolTip(
            "启用 sfm_accel 加速内核；不可用或关闭时回退纯 Python，结果一致但较慢。\n"
            "仅在使用内置 SfM（OpenCV）位姿估算时生效。"
        )
        self.sfm_accel_label = StyledLabel("SfM 加速:", font_size=11, color=C["text_secondary"])

        f2.addRow(self.loop_label, self.loop_cb)
        f2.addRow(self.pgo_label, self.pgo_cb)
        f2.addRow(self.self_calib_label, self.self_calib_cb)
        f2.addRow(self.global_match_label, self.global_match_cb)
        f2.addRow(self.sfm_accel_label, self.sfm_accel_cb)
        self._apply_form_label_width(f2)
        cl.addLayout(f2)

        cl.addWidget(self._make_step_header("高斯训练"))
        f3 = self._make_form()
        f3.addRow(StyledLabel("训练轮次:", font_size=11, color=C["text_secondary"]), self.epochs_spin)
        f3.addRow(StyledLabel("高斯上限:", font_size=11, color=C["text_secondary"]), self.max_gaussians_spin)
        f3.addRow(StyledLabel("SH 阶数:", font_size=11, color=C["text_secondary"]), self.sh_degree_combo)
        f3.addRow(StyledLabel("SH 升温步数:", font_size=11, color=C["text_secondary"]), self.sh_warmup_spin)
        f3.addRow(StyledLabel("SSIM 升温步数:", font_size=11, color=C["text_secondary"]), self.ssim_warmup_spin)
        f3.addRow(StyledLabel("SSIM 最大权重:", font_size=11, color=C["text_secondary"]), self.ssim_weight_spin)
        f3.addRow(StyledLabel("动态背景:", font_size=11, color=C["text_secondary"]), self.random_bg_cb)
        f3.addRow(StyledLabel("焦距自校准:", font_size=11, color=C["text_secondary"]), self.train_focal_cb)
        f3.addRow(self.amp_label, self.amp_cb)
        f3.addRow(StyledLabel("计算设备:", font_size=11, color=C["text_secondary"]), self.device_combo)
        self._apply_form_label_width(f3)
        cl.addLayout(f3)

        parent_layout.addWidget(card)

        # 输入类型切换（视频 / 图片集）：控件加入布局后再首次调用，
        # 避免 setRowVisible / setVisible 作用于无父级控件时闪出独立小窗口。
        self._scale_by_mode = {
            "video": self.scale_spin.value(),
            "images": float(DEFAULT_IMAGE_SCALE),
        }
        self._active_input_mode = "video"
        self.input_type_combo.currentTextChanged.connect(self._on_input_mode_changed)
        self.video_edit.textChanged.connect(self._on_input_path_changed)
        self.scale_spin.valueChanged.connect(self._on_scale_changed)
        self._on_input_mode_changed(self.input_type_combo.currentText())

        self._on_pose_estimator_changed(self.pose_estimator_combo.currentText())
        self.pose_estimator_combo.currentTextChanged.connect(self._on_pose_estimator_changed)
        # 同样需在控件加入布局后再切换可见性，避免无父级 setVisible(True) 闪出独立小窗口。
        self._on_device_changed(self.device_combo.currentText())

    def _resolve_device(self) -> str:
        device = self._device_map.get(self.device_combo.currentText(), "auto")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def _get_render_config(self, device: Optional[str] = None,
                           image_width: Optional[int] = None,
                           image_height: Optional[int] = None):
        """按设备与帧分辨率缓存后端选择与配置推导结果，避免重复预检/探测。"""
        device = device or self._resolve_device()
        w = int(image_width) if image_width else 0
        h = int(image_height) if image_height else 0
        key = (device, w, h)
        if key not in self._render_cfg_cache:
            _, cfg = _select_backend_and_config(device, w or None, h or None)
            self._render_cfg_cache[key] = cfg
        return self._render_cfg_cache[key]

    def _max_gaussians_tooltip(self, device, cfg, image_w=None, image_h=None,
                               auto_cap=None, extra=""):
        cap = int(auto_cap if auto_cap is not None else cfg.max_gaussians)
        cap_txt = format_count_4(cap)
        if cfg.source == "cuda-nvrtc":
            if image_w and image_h:
                res_note = f"实际帧分辨率 {image_w}x{image_h}"
            else:
                res_note = "参考分辨率 1920x1080（训练开始时按实际帧尺寸重算）"
            head = f"当前设备（{device}）按{res_note}估算的自适应上限 {cap_txt}"
        elif cfg.source == "cpu":
            head = f"当前设备（{device}）按系统内存 {cfg.hardware_gb:.1f}GB 分档的保守上限 {cap_txt}"
        else:
            head = f"当前设备（{device}）PyTorch 逐像素档位（可用显存 {cfg.hardware_gb:.1f}GB）上限 {cap_txt}"
        return (
            f"{head}，来源：{cfg.source}。\n"
            f"可在此范围内手动下调以降低显存/内存占用。{extra}"
        )

    def _set_max_gaussians_pending(self):
        """尚未指定有效输入时，高斯上限保持待估算状态。"""
        self._current_render_cfg = None
        self._auto_max_gaussians = None
        self.max_gaussians_spin.set_read_only(True)
        self.max_gaussians_spin.setRange(10000, 10000)
        self.max_gaussians_spin.setSingleStep(10000)
        self.max_gaussians_spin.set_placeholder("—")
        self.max_gaussians_spin.setToolTip(
            "请先选择视频文件或图片集文件夹，随后按实际帧尺寸估算自动高斯上限。"
        )

    def _refresh_auto_max_gaussians(self):
        """按当前输入（视频首帧 / 图片集首张 × 缩放）与设备估算自动高斯上限。"""
        probe_w, probe_h = self._probe_input_dimensions()
        if not probe_w or not probe_h:
            self._set_max_gaussians_pending()
            return
        device = self._resolve_device()
        cfg = self._get_render_config(device, probe_w, probe_h)
        old_auto = self._auto_max_gaussians
        old_val = self.max_gaussians_spin.value()
        was_auto = (
            old_auto is None
            or self.max_gaussians_spin.is_read_only()
            or old_val == int(old_auto)
        )
        auto_max = int(cfg.max_gaussians)
        self._auto_max_gaussians = auto_max
        self.max_gaussians_spin.set_read_only(False)
        self.max_gaussians_spin.setRange(10000, auto_max)
        val = auto_max if was_auto else max(10000, min(auto_max, old_val))
        self.max_gaussians_spin.setValue(val)
        self.max_gaussians_spin.setSingleStep(max(auto_max // 20, 5000))
        extra = ""
        if not was_auto and old_val > auto_max:
            extra = "（手动值超过当前自动上限，已按自动上限处理）"
        if was_auto or val == auto_max:
            self._current_render_cfg = cfg
        else:
            self._current_render_cfg = replace(cfg, max_gaussians=int(val))
        self.max_gaussians_spin.setToolTip(
            self._max_gaussians_tooltip(
                device, cfg, probe_w, probe_h, auto_max, extra)
        )

    def _on_input_path_changed(self, _text: str):
        self._refresh_auto_max_gaussians()

    def _on_scale_changed(self, _value: float):
        self._refresh_auto_max_gaussians()

    def _probe_input_dimensions(self):
        """按当前输入类型与画面缩放估算实际帧尺寸 (w, h)；失败返回 (None, None)。"""
        path = self.video_edit.text().strip()
        try:
            scale = float(self.scale_spin.value())
        except Exception:
            scale = 1.0
        try:
            if self._is_image_input():
                if not path or not os.path.isdir(path):
                    return None, None
                files = list_image_files(path)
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
            else:
                if not path or not os.path.isfile(path):
                    return None, None
                cap = cv2.VideoCapture(path)
                try:
                    if not cap.isOpened():
                        return None, None
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                finally:
                    cap.release()
                if w <= 0 or h <= 0:
                    return None, None
        except Exception:
            return None, None
        ww = int(w * scale)
        hh = int(h * scale)
        if ww % 2 != 0:
            ww += 1
        if hh % 2 != 0:
            hh += 1
        return max(ww, 2), max(hh, 2)

    def _on_device_changed(self, _text: str):
        self._refresh_auto_max_gaussians()
        is_cuda = self._resolve_device() == "cuda"
        self.amp_label.setVisible(is_cuda)
        self.amp_cb.setVisible(is_cuda)
        if not is_cuda:
            self.amp_cb.setChecked(False)

    def _on_pose_estimator_changed(self, text: str):
        is_colmap = text == "COLMAP"
        for widget in (
            self.feature_type_label, self.feature_type_combo,
            self.focal_guess_label, self.focal_guess_cb,
            self.loop_label, self.loop_cb,
            self.pgo_label, self.pgo_cb,
            self.self_calib_label, self.self_calib_cb,
            self.global_match_label, self.global_match_cb,
            self.sfm_accel_label, self.sfm_accel_cb,
        ):
            widget.setVisible(not is_colmap)

    def _is_image_input(self) -> bool:
        return self.input_type_combo.currentIndex() == 1

    def _on_input_mode_changed(self, _text: str):
        new_mode = "images" if self._is_image_input() else "video"
        old_mode = getattr(self, "_active_input_mode", new_mode)
        if new_mode != old_mode:
            # 两种模式各自记住缩放值：视频默认 0.5，图片集默认 1.0
            self._scale_by_mode[old_mode] = self.scale_spin.value()
            self.scale_spin.setValue(
                self._scale_by_mode.get(
                    new_mode,
                    DEFAULT_IMAGE_SCALE if new_mode == "images" else DEFAULT_VIDEO_SCALE,
                )
            )
            self._active_input_mode = new_mode
            # 清空与新模式不匹配的路径，避免把文件/文件夹误当作新类型的输入
            path = self.video_edit.text().strip()
            if new_mode == "images" and path and not os.path.isdir(path):
                self.video_edit.clear()
            elif new_mode == "video" and path and not os.path.isfile(path):
                self.video_edit.clear()

        is_images = new_mode == "images"
        self.video_label.setText("图片文件夹:" if is_images else "视频文件:")
        # 采样模式 / 采样帧率 / 最少帧数仅用于视频抽帧
        for widget in (self.sampling_combo, self.fps_spin, self.min_frames_spin):
            self._frame_form.setRowVisible(widget, not is_images)
        self.image_mode_hint.setVisible(is_images)
        self._refresh_auto_max_gaussians()

    def _apply_theme(self):
        self.setStyleSheet(f"""
            QWidget {{
                background-color: transparent;
                color: {C['text_primary']};
                font-family: {FONT_SANS};
                font-size: 13px;
            }}
            QMainWindow {{ background-color: {C['bg']}; }}
            QWidget#centralRoot {{ background-color: {C['bg']}; }}
            QFrame#tabPill {{
                background-color: {C['bg_panel']};
                border: 1px solid {C['border_light']};
                border-radius: {RADIUS_BTN}px;
            }}
            {TAB_QSS}
            {line_edit_qss("QLineEdit")}
            QCheckBox {{
                color: {C['text_primary']};
                font-size: 13px;
                font-weight: 500;
                spacing: {SPACING_3}px;
                font-family: {FONT_SANS};
                background: transparent;
            }}
            QCheckBox:hover {{ color: {C['on_accent']}; }}
            QCheckBox:pressed, QCheckBox:focus {{ color: {C['text_primary']}; }}
            QCheckBox:disabled {{ color: {C['text_disabled']}; }}
            QCheckBox::indicator {{ width: 16px; height: 16px; }}
            {_scrollbar_qss()}
            QToolTip {{
                background-color: {C['bg_popup']};
                color: {C['text_primary']};
                border: 1px solid {C['border_hover']};
                padding: 4px 8px;
                font-family: {FONT_SANS};
                font-size: 13px;
            }}
            QMessageBox {{ background-color: {C['bg_panel']}; }}
            QMessageBox QLabel {{
                color: {C['text_primary']};
                background-color: transparent;
                font-size: 13px;
                font-family: {FONT_SANS};
            }}
            QMessageBox QPushButton {{
                background-color: {C['btn_bg']};
                color: {C['text_primary']};
                border: 1px solid {C['btn_border']};
                border-radius: {RADIUS_BTN}px;
                padding: {SPACING_2}px {SPACING_4}px;
                font-size: 13px;
                font-weight: 600;
                min-width: 72px;
                font-family: {FONT_SANS};
            }}
            QMessageBox QPushButton:focus {{ border-color: {C['border_focus']}; }}
            QMessageBox QPushButton:hover {{
                background-color: {C['btn_hover']};
                border-color: {C['btn_hover_border']};
            }}
            QMessageBox QPushButton:pressed {{
                background-color: {C['btn_pressed']};
                border-color: {C['btn_pressed_border']};
            }}
            QMessageBox QPushButton:disabled {{
                background-color: {C['btn_disabled_bg']};
                color: {C['btn_disabled_fg']};
                border-color: {C['btn_disabled_border']};
            }}
        """)

    def _switch_tab(self, idx):
        self.stacked.setCurrentIndex(idx)
        btns = [self.tab_btn_preview, self.tab_btn_logs, self.tab_btn_loss]
        for i, btn in enumerate(btns):
            btn.setObjectName("tabBtnActive" if i == idx else "tabBtnInactive")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def _browse_file(self, kind, target_edit):
        if kind == "video":
            if self._is_image_input():
                path = QFileDialog.getExistingDirectory(self, "选择图片集文件夹")
            else:
                path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "视频文件 (*.mp4 *.avi *.mov *.mkv);;所有文件 (*)")
        elif kind == "output":
            path, _ = QFileDialog.getSaveFileName(self, "保存 PLY", "output.ply", "PLY 文件 (*.ply);;所有文件 (*)")
        else:
            path = QFileDialog.getExistingDirectory(self, "选择工作目录")
        if path:
            target_edit.setText(path)
            if kind == "video":
                if self._is_image_input():
                    self._show_image_set_preview(path)
                else:
                    self._show_single_preview(path)

    def _show_image_set_preview(self, image_dir):
        """读取图片集中间位置的一张图片作为预览（兼容中文路径）。"""
        try:
            files = list_image_files(image_dir)
            if not files:
                return
            img = read_image_bgr(files[len(files) // 2])
            if img is not None:
                self.preview_widget.set_image(img)
        except Exception:
            pass

    def _show_single_preview(self, vp):
        """读取视频中间帧作为预览；失败时回退到第 0 帧。"""
        cap = None
        try:
            cap = cv2.VideoCapture(vp)
            if not cap.isOpened():
                return
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            if ok:
                self.preview_widget.set_image(frame)
        except Exception:
            pass
        finally:
            if cap is not None:
                cap.release()

    def _on_start(self):
        is_images = self._is_image_input()
        input_mode = "images" if is_images else "video"
        source = self.video_edit.text().strip()
        output = self.output_edit.text().strip()
        workdir = self.workdir_edit.text().strip() or "./workdir"

        if is_images:
            if not source or not os.path.isdir(source):
                QMessageBox.warning(self, "提示", "请选择有效的图片文件夹。")
                return
            try:
                n_images = len(list_image_files(source))
            except OSError:
                n_images = 0
            if n_images < 2:
                QMessageBox.warning(
                    self, "提示",
                    "该文件夹中未找到足够的图片（至少需要 2 张 jpg/jpeg/png/bmp/tif/tiff/webp）。",
                )
                return
        elif not source or not os.path.isfile(source):
            QMessageBox.warning(self, "提示", "请选择有效的视频文件。")
            return
        if not output:
            QMessageBox.warning(self, "提示", "请指定输出文件名。")
            return

        mode_map = {"均匀采样": "uniform", "智能采样": "smart", "两阶段采样": "two-stage"}
        sampling_mode = mode_map.get(self.sampling_combo.currentText(), "uniform")

        sh_text = self.sh_degree_combo.currentText()
        sh_degree = int(sh_text[0]) if sh_text else 0

        device = self._resolve_device()

        pose_estimator = "colmap" if self.pose_estimator_combo.currentIndex() == 1 else "opencv"
        _ft_idx = self.feature_type_combo.currentIndex()
        feature_type = "rootsift" if _ft_idx == 2 else ("sift" if _ft_idx == 1 else "orb")

        # 取得文本框里尚未回车提交的值（如刚输入的高斯上限 / 缩放）
        try:
            self.max_gaussians_spin._commit_value()
            self.scale_spin._commit_value()
        except Exception:
            pass
        probe_w, probe_h = self._probe_input_dimensions()
        base_cfg = self._get_render_config(device, probe_w, probe_h)
        spin_max = int(self.max_gaussians_spin.value())
        is_auto = (
            self._auto_max_gaussians is None
            or self.max_gaussians_spin.is_read_only()
            or spin_max == int(self._auto_max_gaussians)
        )
        pending_warn = None
        if is_auto:
            render_config = base_cfg
            self._auto_max_gaussians = base_cfg.max_gaussians
            self._current_render_cfg = base_cfg
            self.max_gaussians_spin.set_read_only(False)
            self.max_gaussians_spin.setRange(10000, base_cfg.max_gaussians)
            self.max_gaussians_spin.setValue(base_cfg.max_gaussians)
            self.max_gaussians_spin.setSingleStep(max(base_cfg.max_gaussians // 20, 5000))
            self.max_gaussians_spin.setToolTip(
                self._max_gaussians_tooltip(
                    device, base_cfg, probe_w, probe_h, base_cfg.max_gaussians)
            )
            spin_max = int(base_cfg.max_gaussians)
        else:
            eff_max = spin_max
            if eff_max > base_cfg.max_gaussians:
                pending_warn = (
                    f"[WARN] 手动高斯上限 {format_count_4(eff_max)} 超过当前分辨率自动上限 "
                    f"{format_count_4(base_cfg.max_gaussians)}，已按自动上限处理"
                )
                eff_max = base_cfg.max_gaussians
            render_config = replace(base_cfg, max_gaussians=int(eff_max))
            spin_max = int(eff_max)
            self.max_gaussians_spin.set_read_only(False)
            self.max_gaussians_spin.setRange(10000, base_cfg.max_gaussians)
            self.max_gaussians_spin.setValue(spin_max)
            self.max_gaussians_spin.setSingleStep(max(base_cfg.max_gaussians // 20, 5000))
            self.max_gaussians_spin.setToolTip(
                self._max_gaussians_tooltip(
                    device, base_cfg, probe_w, probe_h, base_cfg.max_gaussians)
            )
            self._current_render_cfg = render_config
            self._auto_max_gaussians = base_cfg.max_gaussians

        config = {
            "input_mode": input_mode,
            "video": "" if is_images else source,
            "images_dir": source if is_images else "",
            "output": output,
            "workdir": workdir,
            "sampling_mode": sampling_mode,
            "fps": self.fps_spin.value(),
            "scale": self.scale_spin.value(),
            "min_frames": self.min_frames_spin.value(),
            "max_frames": self.max_frames_spin.value(),
            "num_epochs": self.epochs_spin.value(),
            "use_focal_guess": self.focal_guess_cb.isChecked(),
            "enable_loop": self.loop_cb.isChecked(),
            "enable_pgo": self.pgo_cb.isChecked(),
            "enable_global_matching": self.global_match_cb.isChecked(),
            "self_calibrate": self.self_calib_cb.isChecked(),
            "self_calib_iter": False,
            "rot_edge_weight": None,
            "pose_outlier_deg": None,
            "ba_threads": 1,
            "feat_workers": None,
            "use_accel": self.sfm_accel_cb.isChecked(),
            "pnp_probe": False,
            "sh_degree": sh_degree,
            "sh_warmup_steps": self.sh_warmup_spin.value(),
            "ssim_warmup_steps": self.ssim_warmup_spin.value(),
            "ssim_weight_max": self.ssim_weight_spin.value(),
            "random_background": self.random_bg_cb.isChecked(),
            "train_focal": self.train_focal_cb.isChecked(),
            "amp": self.amp_cb.isChecked(),
            "device": device,
            "pose_estimator": pose_estimator,
            "feature_type": feature_type,
            "render_config": render_config,
            "max_gaussians_auto": bool(is_auto),
        }

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status_dot.set_status("running")
        self.status_text.setText("运行中…")
        self.status_text.setStyleSheet(label_qss(C["text_secondary"], 10))
        self.progress_bar.setValue(0)
        self.progress_label.setText("准备启动…")
        self.progress_label.setStyleSheet(label_qss(C["text_secondary"], 10))
        self.log_viewer.clear()

        has_ckpt = Path(workdir, "training_state.pt").exists()

        self._log("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        self._log("  3D 高斯泼溅重建 启动")
        self._log("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        self._log(f"[INFO] 输出:      {config['output']}")
        if is_images:
            self._log(f"[INFO] 图片集:    {config['images_dir']}")
            self._log(f"[INFO] 缩放比例:  {config['scale']:.2f}")
            self._log(f"[INFO] 最多帧数:  {config['max_frames']}")
        else:
            self._log(f"[INFO] 视频:      {config['video']}")
            self._log(f"[INFO] 采样模式:  {config['sampling_mode']}")
            self._log(f"[INFO] 帧率:      {config['fps']} FPS")
            self._log(f"[INFO] 缩放比例:  {config['scale']:.2f}")
            self._log(f"[INFO] 帧数范围:  {config['min_frames']}–{config['max_frames']}")
        self._log(f"[INFO] 位姿估算:  {config['pose_estimator']}")
        self._log(f"[INFO] 初始焦距:  {'开（1.0×长边）' if config['use_focal_guess'] else '关'}")
        self._log(f"[INFO] 训练轮次:  {config['num_epochs']}")

        tag = "自适应上限" if is_auto else "手动下调"
        self._log(f"[INFO] 高斯上限:  {format_count_4(spin_max)}（{tag}，按设备 {device}，"
                  f"硬件 {render_config.hardware_gb:.1f}GB）")
        if pending_warn:
            self._log(pending_warn)

        self._log(f"[INFO] 计算设备:  {config['device']}")
        self._log(f"[INFO] 工作目录:  {config['workdir']}")
        self._log(f"[INFO] 续训检查点: {'有（将续训）' if has_ckpt else '无（从头训练）'}")
        self._log(f"[INFO] SH 阶数:   {config['sh_degree']}")
        self._log(f"[INFO] SH 升温:   {config['sh_warmup_steps']} 步")
        self._log(f"[INFO] SSIM 升温: {config['ssim_warmup_steps']} 步")
        self._log(f"[INFO] 动态背景:  {'是' if config['random_background'] else '否'}")
        self._log(f"[INFO] 焦距自校准: {'是' if config['train_focal'] else '否'}")

        if config["pose_estimator"] == "opencv":
            self._log(f"[INFO] 特征描述子: {config['feature_type']}")
            self._log(f"[INFO] 回环检测:  {'开' if config['enable_loop'] else '关'}")
            self._log(f"[INFO] 位姿图优化: {'开' if config['enable_pgo'] else '关'}")
            self._log(f"[INFO] 畸变自标定: {'开' if config['self_calibrate'] else '关'}")
            self._log(f"[INFO] 全局匹配:  {'开' if config['enable_global_matching'] else '关'}")
            self._log(f"[INFO] SfM 加速:  {'开' if config['use_accel'] else '关'}")
        self.worker = PipelineWorker(config)
        self.worker.log_signal.connect(self._append_log)
        self.worker.progress_signal.connect(self._update_progress)
        self.worker.finished_signal.connect(self._on_finished)
        self.worker.frame_paths_signal.connect(self._show_preview_frames)
        self.worker.loss_signal.connect(self._on_loss_update)
        if hasattr(self.worker, "render_config_signal"):
            self.worker.render_config_signal.connect(self._on_worker_render_config)
        self.worker.start()

    def _on_worker_render_config(self, info):
        """同步工作线程最终使用的渲染配置（实际分辨率重算 / OOM 下调）。"""
        try:
            cfg = info.get("config")
            if cfg is None:
                return
            auto_cap = max(10000, int(info.get("auto_cap", cfg.max_gaussians)))
            val = max(10000, min(auto_cap, int(cfg.max_gaussians)))
            w = info.get("width")
            h = info.get("height")
            self._current_render_cfg = cfg
            self._auto_max_gaussians = auto_cap
            self.max_gaussians_spin.setRange(10000, auto_cap)
            self.max_gaussians_spin.setValue(val)
            self.max_gaussians_spin.setSingleStep(max(auto_cap // 20, 5000))
            self.max_gaussians_spin.setToolTip(
                self._max_gaussians_tooltip(
                    self._resolve_device(), cfg, w, h, auto_cap,
                    "（OOM 后已自动下调）" if info.get("oom")
                    else ("（NVRTC 执行失败，已回退 PyTorch 逐像素）" if info.get("fallback") else ""))
            )
        except Exception:
            pass

    def _on_stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self._log("\n[STOP] 正在停止…")

    def _on_finished(self, success, message):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

        canceled = (not success) and message == "已取消"

        if success:
            self.status_dot.set_status("done")
            self.status_text.setText("完成")
            self.status_text.setStyleSheet(label_qss(C["success"], 10))
            self.progress_bar.setValue(100)
            self.progress_label.setText("重建完成！")
            self.progress_label.setStyleSheet(label_qss(C["success"], 10))
            self._log(f"[OK] {message}")
            self._log("[DONE] SfM 重建完成！请在输出目录查看结果。")
        elif canceled:
            self.status_dot.set_status("idle")
            self.status_text.setText("已取消")
            self.status_text.setStyleSheet(label_qss(C["text_muted"], 10))
            self.progress_label.setText("已取消")
            self.progress_label.setStyleSheet(label_qss(C["text_muted"], 10))
            self._log(f"[STOP] {message}")
        else:
            self.status_dot.set_status("error")
            self.status_text.setText("失败")
            self.status_text.setStyleSheet(label_qss(C["danger"], 10))
            self.progress_label.setText("重建失败")
            self.progress_label.setStyleSheet(label_qss(C["danger"], 10))
            self._log(f"[ERR] {message}")

        self._refresh_resume_hint()

    def _append_log(self, msg):
        self.log_viewer.append_log(msg)

    def _log(self, msg):
        self.log_viewer.append_log(msg)

    def _update_progress(self, pct, text):
        self.progress_bar.setValue(pct)
        self.progress_label.setText(text)

    def _on_loss_update(self, data):
        self.loss_curve_page.update_from_data(data)

    def _show_preview_frames(self, frame_paths):
        self._preview_paths = list(frame_paths)
        self._preview_page = 0
        self._render_preview_page()

    def _preview_available_width(self) -> int:
        return max(0, self.thumb_scroll.viewport().width())

    def _preview_available_height(self) -> int:
        return max(0, self.thumb_scroll.viewport().height())

    def _compute_preview_cols(self) -> int:
        avail = self._preview_available_width()
        card_w = 192
        cols = max(1, (avail + 8) // card_w)
        return min(cols, 10)

    def _compute_preview_rows(self) -> int:
        avail = self._preview_available_height()
        card_h = 166
        rows = max(1, (avail + 8) // card_h)
        return min(rows, 10)

    def _clear_thumbnails(self):
        while self.thumb_layout.count():
            item = self.thumb_layout.takeAt(0)
            layout = item.layout() if item else None
            if layout is not None:
                while layout.count():
                    li = layout.takeAt(0)
                    w = li.widget() if li else None
                    if w is not None:
                        w.hide()
                        w.deleteLater()

    def _preview_total_pages(self) -> int:
        n = len(self._preview_paths)
        return max(1, (n + self._preview_per_page - 1) // self._preview_per_page)

    def _render_preview_page(self):
        """按当前视口大小重算分页并渲染缩略图。"""
        self._preview_cols = self._compute_preview_cols()
        self._preview_rows = self._compute_preview_rows()
        self._preview_per_page = self._preview_cols * self._preview_rows

        scroll_pos = self.thumb_scroll.verticalScrollBar().value()
        self._clear_thumbnails()

        n = len(self._preview_paths)
        total_pages = self._preview_total_pages()
        self._preview_page = max(0, min(self._preview_page, total_pages - 1))
        start = self._preview_page * self._preview_per_page
        end = min(start + self._preview_per_page, n)
        page_paths = self._preview_paths[start:end]

        for i, fp in enumerate(page_paths):
            global_idx = start + i
            if i % self._preview_cols == 0:
                row = QHBoxLayout()
                row.setSpacing(SPACING_2)
                row.setAlignment(Qt.AlignCenter)
                self.thumb_layout.addLayout(row)

            try:
                img = cv2.imread(fp)
                if img is None:
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                pix = QPixmap.fromImage(QImage(img.tobytes(), img.shape[1], img.shape[0], img.shape[1] * 3, QImage.Format_RGB888))
                pix = pix.scaled(180, 130, Qt.KeepAspectRatio, Qt.SmoothTransformation)

                lbl = QLabel()
                lbl.setPixmap(pix)
                lbl.setAlignment(Qt.AlignCenter)
                lbl.setStyleSheet(
                    f"QLabel {{ background-color: {C['bg']}; "
                    f"border: 1px solid {C['border_light']}; "
                    f"border-radius: {RADIUS_INPUT}px; }}"
                )

                card = QWidget()
                card.setObjectName("thumbCard")
                card.setAttribute(Qt.WA_StyledBackground, True)
                card.setStyleSheet(
                    f"QWidget#thumbCard {{ background-color: {C['bg_card']}; "
                    f"border: 1px solid {C['border_light']}; "
                    f"border-radius: {RADIUS_BTN}px; }}"
                )
                cl = QVBoxLayout(card)
                cl.setContentsMargins(4, 4, 4, 4)
                cl.setSpacing(SPACING_1)
                cl.addWidget(lbl)

                fl = StyledLabel(f"帧 {global_idx}", font_size=9, color=C["text_muted"])
                fl.setAlignment(Qt.AlignCenter)
                cl.addWidget(fl)

                row.addWidget(card)
            except Exception:
                pass

        self.prev_page_btn.setEnabled(self._preview_page > 0)
        self.next_page_btn.setEnabled(self._preview_page < total_pages - 1)
        if n > 0:
            self.page_label.setText(f"帧 {start}–{end - 1} / {n}  （第 {self._preview_page + 1}/{total_pages} 页，每页 {self._preview_per_page}）")
        else:
            self.page_label.setText("无帧可预览")
        self.thumb_scroll.verticalScrollBar().setValue(min(scroll_pos, self.thumb_scroll.verticalScrollBar().maximum()))

    def _preview_prev_page(self):
        if self._preview_page > 0:
            self._preview_page -= 1
            self._render_preview_page()

    def _preview_next_page(self):
        total_pages = self._preview_total_pages()
        if self._preview_page < total_pages - 1:
            self._preview_page += 1
            self._render_preview_page()

    def _schedule_preview_relayout(self):
        if not self._preview_paths:
            return
        if self._resize_timer is None:
            self._resize_timer = QTimer(self)
            self._resize_timer.setSingleShot(True)
            self._resize_timer.timeout.connect(self._on_preview_resize_timeout)
        self._resize_timer.start(150)

    def _on_preview_resize_timeout(self):
        new_cols = self._compute_preview_cols()
        new_rows = self._compute_preview_rows()
        if new_cols != self._preview_cols or new_rows != self._preview_rows:
            self._render_preview_page()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._schedule_preview_relayout()

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(3000)
        event.accept()


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def main():
    setup_logging()
    set_affinity_to_all_cores()
    app = QApplication(sys.argv)
    app.setStyle(AppStyle())
    app.setApplicationName("3D Gaussian Splatting")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
