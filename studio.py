"""Asistente de escritorio para Colab Bridge (PySide6)."""
import codecs
import html
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from math import cos, tau
from string import Template

from PySide6.QtCore import Qt, QSize, QTimer, QUrl, Signal, QSettings, QPointF, QPoint, QRectF, QLockFile, QProcess
from PySide6.QtGui import (QColor, QDesktopServices, QPainter, QPen, QPolygonF, QTextCursor, QIcon,
                           QImage, QPixmap, QTextCharFormat, QActionGroup)
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QPushButton, QFrame, QGridLayout,
    QVBoxLayout, QHBoxLayout, QComboBox, QCheckBox, QLineEdit, QPlainTextEdit, QTextEdit, QProgressBar,
    QScrollArea, QMessageBox, QFileDialog, QSizePolicy, QDialog, QTextBrowser, QMenu, QWidgetAction)
import colab_t3 as cli
import models
import bridge
import galician
import backends

ROOT = Path(__file__).resolve().parent
PY = Path(sys.executable).with_name("python.exe") if os.name == "nt" else Path(sys.executable)

# nombre (EN), nombre (ES), VRAM, valor para --gpu
GPU_OPTIONS = [
    ("A100, H100 & G4", "A100, H100 y G4", "40-96 GB", cli.DEFAULT_GPU),
    ("A100", "A100", "40 / 80 GB", "A100"),
    ("H100", "H100", "80 GB", "H100"),
    ("G4", "G4", "96 GB", "G4"),
    ("L4", "L4", "24 GB", "L4"),
    ("T4", "T4", "16 GB", "T4"),
]
# Nombre real informado por la VM -> indice en GPU_OPTIONS.
GPU_NAME_MATCHERS = (
    ("A100", 1), ("H100", 2), ("H200", 2), ("G4", 3), ("RTX PRO 6000", 3),
    ("L4", 4), ("T4", 5),
)
OFFLINE_RECONNECT_THRESHOLD = 3
STATUS_FAILURE_THRESHOLD = 3
POLL_INTERVAL = 60
POLL_DEADLINE = 150
TASK_DEADLINE = 300
SESSION_WARNING_SECONDS = 11 * 3600
CATALOG_HEALTH_INTERVAL = 6 * 3600
CATALOG_HEAD_TIMEOUT = 8


def remote_status_note(rc=1, out=""):
    rows = [row.strip() for row in str(out or "").splitlines() if row.strip()]
    return rows[-1][:200] if rows else f"status failed (codigo {rc})"


def _catalog_head_status(url, timeout=CATALOG_HEAD_TIMEOUT):
    req = urllib.request.Request(url, method="HEAD",
                                 headers={"User-Agent": "colab-t3/" + cli.VERSION})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return int(getattr(response, "status", 200))
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except Exception:
        return None


def catalog_head_check(path=None, head=None, timeout=CATALOG_HEAD_TIMEOUT):
    """Comprueba con HEAD el catalogo GGUF; separa 404 confirmados de no verificables."""
    sources = []
    if path:
        sources.append(Path(path))
    bundled = ROOT / "catalog.json"
    if bundled not in sources:
        sources.append(bundled)
    rows = None
    source = bundled
    for candidate in sources:
        try:
            rows = json.loads(candidate.read_text(encoding="utf-8-sig"))
            source = candidate
            break
        except (OSError, ValueError):
            continue
    if rows is None:
        return {"missing": [], "unverified": [], "checked": False, "source": str(source)}
    checks = []
    def split_files(value):
        return [part.strip() for part in str(value or "").split(",") if part.strip()]
    for row in rows if isinstance(rows, list) else []:
        try:
            _name, repo, _kind, _q4, _q6, _kv, _limit, *extras = row
            projection = extras[0] if extras and extras[0] else ""
            model_file = (extras[1] if len(extras) > 1 and extras[1]
                          else repo.split("/")[1].removesuffix("-GGUF") + "-Q4_K_M.gguf")
            for filename in split_files(model_file) + split_files(projection):
                checks.append((repo, filename,
                               f"https://huggingface.co/{repo}/resolve/main/{filename}"))
        except (ValueError, TypeError, IndexError):
            continue
    check = head or (lambda url: _catalog_head_status(url, timeout=timeout))
    def one(item):
        repo, filename, url = item
        try:
            status = check(url)
        except Exception:
            status = None
        return (repo, filename, status)
    results = []
    if checks:
        with ThreadPoolExecutor(max_workers=min(8, len(checks))) as pool:
            results = list(pool.map(one, checks))
    missing = [item for item in results if item[2] in (404, 410)]
    unverified = [item for item in results if item[2] not in (200, 404, 410)]
    return {"missing": missing, "unverified": unverified, "checked": True, "source": str(source)}


def catalog_missing_files(path=None, head=None, timeout=CATALOG_HEAD_TIMEOUT):
    """Atajo: solo filas con 404/410 confirmado (no incluye errores de red/auth)."""
    return catalog_head_check(path, head=head, timeout=timeout)["missing"]


def gpu_index_for_name(name):
    text = str(name or "").upper()
    for needle, index in GPU_NAME_MATCHERS:
        if needle in text:
            return index
    return None


def notification_sound():
    """Reproduce el aviso sonoro del sistema al encontrar una GPU."""
    if os.name == "nt":
        try:
            import winsound
            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
            return
        except Exception:
            pass
    QApplication.beep()
CATEGORIES = [
    ("All", "Todos", "Todos"),
    ("Coding", "Programación", "Programación"),
    ("Reasoning", "Razonamiento", "Razonamiento"),
    ("General", "General", "General"),
    ("Vision", "Visión", "Visión"),
]
CATEGORY_EN = {"Programación": "Coding", "Razonamiento": "Reasoning", "General": "General",
               "Visión": "Vision", "Externo": "External", "Todos": "All"}

PALETTES = {
    "dark": dict(
        window="#0a1220", panel="#121e32", panel2="#0f1a2b", header="#0d1829", footer="#0f1a2b",
        border="#24395a", divider="#223655", text="#e9f1ff", muted="#9db2d4", strong="#ffffff",
        tag="#8fb4ff", pill_bg="#1a3157", pill_text="#c3d8ff", pill_hi_bg="#4d82ff", pill_hi_text="#ffffff",
        accent="#5b8cff", on_accent="#ffffff",
        input_bg="#0c1729", input_border="#2e466b", input_hover="#152744",
        btn_bg="#1b2d4a", btn_border="#36527d", btn_text="#e7efff", btn_hover="#25406a",
        primary="#3f6ff0", primary_hover="#2f5fdc", primary_border="#5b8cff",
        danger_bg="#3b1a24", danger_border="#853a4d", danger_text="#ffb9b2", danger_hover="#54232f",
        stop_bg="#e03131", stop_hover="#c92a2a", stop_border="#ff6b6b", stop_text="#ffffff",
        flat="#a9c3ea", flat_hover_bg="#1a3053", flat_hover="#ffffff",
        alert_bg="#3b1d1d", alert_border="#7d3c3c", alert_text="#ffd0c8",
        disabled_bg="#182438", disabled_text="#64758f", disabled_border="#22334c",
        tile_bg="#14233c", tile_hover="#192b48", tile_border="#2a4166", tile_checked="#1b3763",
        tile_checked_border="#5b8cff", tile_title="#eef4ff", tile_detail="#a9bfe0", tile_badge="#8fb4ff",
        tile_disabled="#697b98", tile_bar_on="#4d82ff", tile_bar_off="#3c5a8f", tile_bar_empty="#20314d",
        ring="#7388ab", ring_checked="#5b8cff",
        chip=("#b9cdff", "#7ea1ff", "#3b6cf0"), chip_pen="#ffffff", chip_lines="#dce8ff",
        console_bg="#060c17", console_border="#243c62", console_text="#d5e4ff", console_title="#8fb4ff",
        bar_bg="#1b2c47", thumb="#2d456b", arrow="#8fa8d0",
        guide_bg="#0f1b2f", guide_card="#14233c", guide_accent_card="#1a3158", guide_border="#263e63",
        guide_text="#e9f1ff", guide_muted="#b3c6e4", guide_hi="#8fb4ff", log_error="#ff9b9b",
        log_ok="#7ee2b8", log_step="#8fc1ff", log_dim="#9db2d4",
    ),
    "light": dict(
        window="#e9eef7", panel="#ffffff", panel2="#f6f8fd", header="#ffffff", footer="#ffffff",
        border="#cfdaea", divider="#d5dfee", text="#14233c", muted="#516585", strong="#0f1c33",
        tag="#2f5fe6", pill_bg="#e1eafb", pill_text="#274fae", pill_hi_bg="#2f5fe6", pill_hi_text="#ffffff",
        accent="#2f5fe6", on_accent="#ffffff",
        input_bg="#ffffff", input_border="#b9c8de", input_hover="#f1f5fd",
        btn_bg="#e8effc", btn_border="#b6c8e6", btn_text="#1b3763", btn_hover="#d8e6ff",
        primary="#2f5fe6", primary_hover="#244dc4", primary_border="#2f5fe6",
        danger_bg="#fdecec", danger_border="#e3a3a3", danger_text="#a92a20", danger_hover="#f9dada",
        stop_bg="#dc2626", stop_hover="#b91c1c", stop_border="#dc2626", stop_text="#ffffff",
        flat="#2f5596", flat_hover_bg="#e1eafb", flat_hover="#1f4699",
        alert_bg="#fdece8", alert_border="#efb6aa", alert_text="#8f2b1c",
        disabled_bg="#e7ebf2", disabled_text="#8b99ad", disabled_border="#d5dce8",
        tile_bg="#f8fafe", tile_hover="#f1f5fd", tile_border="#c9d6ea", tile_checked="#e3edff",
        tile_checked_border="#2f5fe6", tile_title="#14233c", tile_detail="#516585", tile_badge="#2f5fe6",
        tile_disabled="#93a1b5", tile_bar_on="#2f5fe6", tile_bar_off="#9db8ef", tile_bar_empty="#dfe6f2",
        ring="#8a9bb5", ring_checked="#2f5fe6",
        chip=("#b1c7ff", "#7198ff", "#2f5fe6"), chip_pen="#ffffff", chip_lines="#dce8ff",
        console_bg="#0b1322", console_border="#24395a", console_text="#d5e4ff", console_title="#8fb4ff",
        bar_bg="#d7e1f2", thumb="#b3c2da", arrow="#516585",
        guide_bg="#ffffff", guide_card="#f7f9fe", guide_accent_card="#e9f0ff", guide_border="#cfdaea",
        guide_text="#14233c", guide_muted="#42567a", guide_hi="#2f5fe6", log_error="#ff9b9b",
        log_ok="#7ee2b8", log_step="#8fc1ff", log_dim="#9db2d4",
    ),
}
_DARK = True


def colors():
    return PALETTES["dark" if _DARK else "light"]


_QSS = Template("""
* { outline: 0; }
QWidget { color: $text; font: 14px 'Segoe UI'; }
QWidget#window, QScrollArea, QWidget#body, QDialog { background: $window; }
QFrame#header { background: $header; border: 0; border-bottom: 1px solid $divider; }
QFrame#footer { background: $footer; border: 0; border-top: 1px solid $divider; }
QFrame#panel { background: $panel; border: 1px solid $border; border-radius: 16px; }
QFrame#console { background: $panel2; border: 1px solid $border; border-radius: 14px; }
QFrame#connector { background: $border; border: none; min-height: 1px; max-height: 1px; }
QLabel { background: transparent; }
QLabel#brand { font-size: 20px; font-weight: 700; color: $strong; }
QLabel#title { font-size: 30px; font-weight: 700; color: $strong; }
QLabel#section { font-size: 15px; font-weight: 700; color: $strong; }
QLabel#jobTime { color: $pill_text; background: $pill_bg; border-radius: 10px; padding: 8px 10px; font-family: Consolas, monospace; font-size: 15px; font-weight: 600; }
QLabel#small { color: $muted; font-size: 13px; }
QLabel#tag { color: $tag; font-weight: 800; font-size: 12px; letter-spacing: 1.5px; }
QLabel#pill { color: $pill_text; background: $pill_bg; border-radius: 13px; padding: 6px 14px; font-weight: 600; font-size: 13px; }
QLabel#pillActive { color: $pill_hi_text; background: $pill_hi_bg; border-radius: 13px; padding: 6px 14px; font-weight: 700; font-size: 13px; }
QLabel#balance { color: $pill_text; background: $pill_bg; border-radius: 12px; padding: 5px 12px; font-weight: 600; font-size: 12px; }
QLabel#alert { color: $alert_text; background: $alert_bg; border: 1px solid $alert_border; border-radius: 10px; padding: 10px 12px; }
QLabel#consoleTitle { color: $console_title; font-size: 11px; font-weight: 800; letter-spacing: 1.5px; }
QPushButton { background: $btn_bg; color: $btn_text; border: 1px solid $btn_border; border-radius: 10px; padding: 9px 16px; min-height: 20px; font-weight: 600; }
QPushButton:hover { background: $btn_hover; border-color: $accent; color: $strong; }
QPushButton:pressed { background: $input_hover; }
QPushButton:disabled { background: $disabled_bg; color: $disabled_text; border-color: $disabled_border; }
QPushButton#primary { background: $primary; color: $on_accent; border: 1px solid $primary_border; padding: 12px 26px; font-size: 15px; font-weight: 700; }
QPushButton#primary:hover { background: $primary_hover; border-color: $primary_hover; color: $on_accent; }
QPushButton#primary:disabled { background: $disabled_bg; color: $disabled_text; border-color: $disabled_border; }
QPushButton#stop { background: $stop_bg; color: $stop_text; border: 1px solid $stop_border; padding: 11px 24px; font-weight: 700; }
QPushButton#stop:hover { background: $stop_hover; border-color: $stop_hover; color: $stop_text; }
QPushButton#danger { background: $danger_bg; color: $danger_text; border: 1px solid $danger_border; }
QPushButton#danger:hover { background: $danger_hover; border-color: $danger_border; color: $strong; }
QPushButton#danger:disabled { background: $disabled_bg; color: $disabled_text; border-color: $disabled_border; }
QPushButton#flat { background: transparent; border: 1px solid transparent; color: $flat; padding: 7px 10px; font-weight: 600; }
QPushButton#flat:hover { background: $flat_hover_bg; color: $flat_hover; border-color: transparent; }
QPushButton#flat:disabled { background: transparent; color: $disabled_text; }
QPushButton#menuBtn { background: $btn_bg; color: $btn_text; border: 1px solid $btn_border; padding: 8px 18px; }
QPushButton#menuBtn:hover { background: $btn_hover; border-color: $accent; color: $strong; }
QPushButton#menuBtn:disabled { background: $disabled_bg; color: $disabled_text; border-color: $disabled_border; }
QPushButton#tile { padding: 0; text-align: left; border-radius: 14px; background: $tile_bg; border: 1px solid $tile_border; }
QPushButton#tile:hover { background: $tile_hover; border-color: $accent; }
QPushButton#tile:checked { background: $tile_checked; border: 2px solid $tile_checked_border; }
QPushButton#tile:disabled { background: $disabled_bg; border-color: $disabled_border; }
QComboBox, QLineEdit { background: $input_bg; color: $text; border: 1px solid $input_border; border-radius: 10px; padding: 8px 14px; min-height: 20px; selection-background-color: $accent; selection-color: $on_accent; }
QComboBox { padding-right: 36px; }
QComboBox:hover, QComboBox:focus, QComboBox:on, QLineEdit:focus { border-color: $accent; background: $input_hover; }
QComboBox:disabled, QLineEdit:disabled { background: $disabled_bg; color: $disabled_text; border-color: $disabled_border; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: top right; width: 36px; border: none; background: transparent; }
QComboBox::down-arrow { image: none; width: 0px; height: 0px; }
QComboBox QAbstractItemView { background: $panel; color: $text; border: 1px solid $border; border-radius: 10px; padding: 4px; outline: 0; selection-background-color: $pill_bg; selection-color: $text; }
QComboBox QAbstractItemView::item { min-height: 30px; padding: 4px 10px; }
QPlainTextEdit, QTextEdit { background: $input_bg; color: $text; border: 1px solid $input_border; border-radius: 10px; padding: 8px; }
QTextEdit#log { background: $console_bg; color: $console_text; border: 1px solid $console_border; border-radius: 10px; font: 13px 'Cascadia Mono', 'Consolas', monospace; padding: 10px; }
QTextBrowser#guideBody { background: $guide_bg; border: 1px solid $border; border-radius: 12px; padding: 8px; color: $guide_text; }
QMenu { background: $panel; color: $text; border: 1px solid $border; border-radius: 12px; padding: 6px; }
QMenu::item { background: transparent; color: $text; padding: 8px 26px 8px 12px; border-radius: 7px; }
QMenu::item:selected { background: $btn_hover; color: $strong; }
QMenu::item:disabled { color: $disabled_text; }
QMenu::separator { height: 1px; background: $border; margin: 6px 8px; }
QMenu::indicator { width: 16px; height: 16px; }
QProgressBar { background: $bar_bg; border: 0; border-radius: 5px; height: 10px; max-height: 10px; }
QProgressBar::chunk { background: $accent; border-radius: 5px; }
QCheckBox { spacing: 8px; color: $text; background: transparent; }
QCheckBox::indicator { width: 18px; height: 18px; border-radius: 5px; border: 1px solid $input_border; background: $input_bg; }
QCheckBox::indicator:hover { border-color: $accent; }
QCheckBox::indicator:checked { background: $accent; border-color: $accent; image: url("$check_icon"); }
QScrollArea { border: 0; background: $window; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: $thumb; border-radius: 4px; min-height: 36px; }
QScrollBar::handle:vertical:hover { background: $accent; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; border: none; background: transparent; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QScrollBar:horizontal { height: 0px; }
QToolTip { background: $panel; color: $text; border: 1px solid $border; padding: 4px 8px; }
""")


def check_icon_path():
    folder = cli.state_dir() / "ui"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "check.png"
    if not path.exists():
        image = QImage(28, 28, QImage.Format_ARGB32)
        image.fill(Qt.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor("#ffffff"), 3.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.drawPolyline(QPolygonF([QPointF(6, 14.5), QPointF(11.5, 20), QPointF(22, 8.5)]))
        painter.end()
        image.save(str(path), "PNG")
    return path


def build_style():
    data = dict(colors())
    data["check_icon"] = check_icon_path().as_posix()
    return _QSS.substitute(data)


def label(text, role="small", wrap=False):
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(role)
    w.setWordWrap(wrap)
    return w


def button(text, fn, role=""):
    w = QPushButton(text)
    w.setObjectName(role)
    w.setCursor(Qt.PointingHandCursor)
    w.clicked.connect(lambda: fn())
    return w


def combo(items):
    return Select(items)


class ActivityBar(QProgressBar):
    def __init__(self):
        super().__init__()
        self.frames = QTimer(self)
        self.frames.setTimerType(Qt.PreciseTimer)
        self.frames.timeout.connect(self.update)

    def showEvent(self, event):
        super().showEvent(event)
        self.frames.start(16)

    def hideEvent(self, event):
        self.frames.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        colors = PALETTES["dark" if _DARK else "light"]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(colors["bar_bg"]))
        width, height = self.width(), self.height()
        radius = height / 2
        painter.drawRoundedRect(self.rect(), radius, radius)
        phase = time.monotonic() % 1.8 / 1.8
        painter.setBrush(QColor(colors["accent"]))
        if self.maximum():
            width *= max(0, self.value()) / self.maximum()
            painter.drawRoundedRect(QRectF(0, 0, width, height), radius, radius)
            painter.setBrush(QColor(255, 255, 255, 85))
        span = width * .23
        x = (width - span) * (1 - cos(tau * phase)) / 2
        painter.drawRoundedRect(QRectF(x, 0, span, height), radius, radius)
        painter.end()


class Select(QComboBox):
    """Desplegable con flecha vectorial moderna (sin el recuadro nativo)."""
    def __init__(self, items=(), accessible=""):
        super().__init__()
        self.setObjectName("select")
        self.setCursor(Qt.PointingHandCursor)
        if accessible:
            self.setAccessibleName(accessible)
        self.addItems(list(items))
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(6)

    def add_option(self, text, value):
        self.addItem(text, value)

    def paintEvent(self, event):
        super().paintEvent(event)
        c = colors()
        opened = self.view().isVisible()
        active = opened or self.underMouse() or self.hasFocus()
        if not self.isEnabled():
            color = c["tile_disabled"]
        else:
            color = c["accent"] if active else c["arrow"]
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(color), 1.9, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.translate(self.width() - 18, self.height() / 2)
        if opened:
            p.rotate(180)
        p.drawPolyline(QPolygonF([QPointF(-5, -2.2), QPointF(0, 2.8), QPointF(5, -2.2)]))
        p.end()


class WaitCombo(Select):
    def __init__(self):
        super().__init__(["30m", "1h", "2h", "3h", "6h", "12h"])
        self.setObjectName("wait")


class HintLabel(QLabel):
    """Pie del asistente. Ocupado: barra redondeada con acento y texto con margen real."""
    def __init__(self):
        super().__init__()
        self.setTextFormat(Qt.PlainText)
        self.setObjectName("small")
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self._busy = False

    def set_busy(self, busy):
        busy = bool(busy)
        self._busy = busy
        self.setObjectName("jobStatus" if busy else "small")
        self.setWordWrap(not busy)
        self.setIndent(0)
        self.style().unpolish(self)
        self.style().polish(self)
        self.updateGeometry()
        self.update()

    def paintEvent(self, event):
        if not self._busy:
            super().paintEvent(event)
            return
        c = colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(0.5, 0.5, max(1, self.width() - 1), max(1, self.height() - 1))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(c["pill_bg"]))
        p.drawRoundedRect(rect, 10, 10)
        p.setBrush(QColor(c["accent"]))
        p.drawRoundedRect(QRectF(9, 8, 4, max(8.0, rect.height() - 16)), 2, 2)
        font = p.font()
        font.setPixelSize(15)
        font.setBold(True)
        p.setFont(font)
        p.setPen(QColor(c["strong"]))
        text_rect = rect.adjusted(24, 0, -14, 0)
        text = p.fontMetrics().elidedText(self.text().replace("\n", " "), Qt.ElideRight, max(0, int(text_rect.width())))
        p.drawText(text_rect, int(Qt.AlignLeft | Qt.AlignVCenter), text)
        p.end()


def row(*items):
    layout = QHBoxLayout()
    layout.setSpacing(10)
    for item in items:
        if item is None:
            layout.addStretch()
        else:
            layout.addWidget(item)
    return layout


def panel(horizontal=False, role="panel"):
    frame = QFrame()
    frame.setObjectName(role)
    layout = (QHBoxLayout if horizontal else QVBoxLayout)(frame)
    if role == "header":
        layout.setContentsMargins(28, 14, 28, 14)
        layout.setSpacing(12)
    elif role == "footer":
        layout.setContentsMargins(28, 14, 28, 14)
        layout.setSpacing(10)
    else:
        layout.setContentsMargins(22, 15, 22, 15)
        layout.setSpacing(10)
    return frame, layout


class Chip(QWidget):
    """Ilustración vectorial de las capas de una GPU."""
    def __init__(self):
        super().__init__()
        self.setFixedSize(144, 96)

    def paintEvent(self, event):
        c = colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        for i in range(3):
            y = 63 - i * 15
            p.setPen(QPen(QColor(c["chip_pen"]), 1.5))
            p.setBrush(QColor(c["chip"][i]))
            p.drawPolygon(QPolygonF([QPointF(13, y), QPointF(72, y - 28), QPointF(131, y), QPointF(72, y + 28)]))
        p.setPen(QPen(QColor(c["chip_lines"]), 1.7))
        for i in range(-2, 3):
            p.drawLine(51 + i * 6, 32 + i * 3, 73 + i * 6, 22 + i * 3)
            p.drawLine(71 + i * 6, 43 + i * 3, 93 + i * 6, 33 + i * 3)
        p.end()


class Tile(QPushButton):
    def __init__(self, title, detail, bars=0, badge=""):
        super().__init__()
        self.setObjectName("tile")
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName(title + " " + detail)
        self.setToolTip(title + "\n" + detail)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.height_ = 126 if bars else 104
        self.setFixedHeight(self.height_)
        self.setStyleSheet(f"min-height:{self.height_}px;max-height:{self.height_}px;")
        self.title, self.detail, self.bars, self.badge = title, detail, bars, badge
        self.gpu_value = None
        self.searching = False
        self.search_label = ""

    def set_searching(self, searching, label=""):
        searching = bool(searching)
        if self.searching == searching and (not searching or self.search_label == label):
            return
        self.searching = searching
        self.search_label = label
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        c = colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        enabled = self.isEnabled()
        searching = self.searching and enabled
        active = (self.isChecked() or searching) and enabled
        color = c["tile_checked_border"] if active else c["ring"]
        if not enabled:
            color = c["tile_disabled"]
        p.setPen(QPen(QColor(color), 1.6))
        cx, cy = self.width() - 24, 25
        p.drawEllipse(QPointF(cx, cy), 8, 8)
        if active:
            p.setBrush(QColor(color))
            p.drawEllipse(QPointF(cx, cy), 4, 4)
        title_c = c["tile_title"] if enabled else c["tile_disabled"]
        detail_c = c["tile_detail"] if enabled else c["tile_disabled"]
        badge_c = c["tile_badge"] if enabled else c["tile_disabled"]
        badge_text = self.badge
        if searching:
            badge_text = self.search_label or "…"
            badge_c = c["tile_checked_border"]
        for text, y, size, tint, bold in [(self.title, 31, 16, title_c, True),
                                           (self.detail, 59, 13, detail_c, False),
                                           (badge_text, 85, 12, badge_c, True)]:
            font = p.font()
            font.setPixelSize(size)
            font.setBold(bold)
            p.setFont(font)
            p.setPen(QColor(tint))
            p.drawText(18, y, p.fontMetrics().elidedText(text, Qt.ElideRight, self.width() - (58 if y == 31 else 34)))
        if self.bars:
            p.setPen(Qt.NoPen)
            width = (self.width() - 36) / 12
            for i in range(12):
                if i < self.bars:
                    tint = c["tile_bar_on"] if (self.isChecked() or searching) else c["tile_bar_off"]
                else:
                    tint = c["tile_bar_empty"]
                if not enabled:
                    tint = c["disabled_bg"]
                p.setBrush(QColor(tint))
                p.drawRoundedRect(QRectF(18 + i * width, 100, width - 3, 8), 2.5, 2.5)
        if searching:
            p.setPen(QPen(QColor(c["tile_checked_border"]), 2))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(QRectF(1.5, 1.5, self.width() - 3, self.height() - 3), 12.5, 12.5)
        p.end()


LOG_RULES = [
    (re.compile(r"ERROR|Traceback|\[!\]|Fallo|fallido|failed", re.I), "log_error"),
    (re.compile(r"^\[OK\]|^==|Listo\.|OK$|verificad|verified", re.I), "log_ok"),
    (re.compile(r"^\[\.\.\]|^\[\.\]|^\[--\]|^>"), "log_step"),
]


class Studio(QWidget):
    output = Signal(str)
    finished = Signal(int)
    found = Signal(int, object)
    stats = Signal(dict)
    completed = Signal(str, object)

    def __init__(self):
        super().__init__()
        self.prefs = QSettings(str(cli.state_dir() / "studio.ini"), QSettings.IniFormat)
        lang = str(self.prefs.value("lang", "en") or "en").lower()
        self.lang = lang if lang in bridge.LANGUAGES else "en"
        self.dark = self.prefs.value("dark", True, type=bool)
        self.setObjectName("window")
        self.setWindowTitle("Colab Bridge")
        self.setWindowIcon(QIcon(str(ROOT / "colab.ico")))
        screen = QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else None
        width = max(660, min(1140, (avail.width() if avail else 1140) - 40))
        height = max(600, min(950, (avail.height() if avail else 950) - 60))
        self.setMinimumSize(640, 560)
        self.resize(width, height)
        self.buffer = ""
        self.stage = ""
        self.searching_gpu = None
        self.speed_num, self.speed_kind, self.speed = "", "test", ""
        self.job = self.proc = self.info = self.selected = None
        self.log_pending = ""
        self.discard_log_line = False
        self.next_poll = 0.0
        saved_gpu = self.prefs.value("gpu", cli.DEFAULT_GPU)
        self.gpu = next((i for i, g in enumerate(GPU_OPTIONS) if g[3] == saved_gpu), 0)
        self.last_wait = self.prefs.value("wait", "3h")
        self.last_ram = self.prefs.value("ram", False, type=bool)
        self.page, self.tiles = 0, []
        self.pending = self.cancelled = False
        self.pending_restart = None
        self.google_connected = False
        self._probe_reason = ""
        self._probe_job = ""
        self.api_only = False
        self.client = self.prefs.value("client", "T3 Code")
        if self.client not in bridge.CLIENTS:
            self.client = "T3 Code"
        self.api_only = self.client not in ("T3 Code", "OpenCode")
        self.exit_after_down = False
        self.retry_at = 0
        self.transcript = []
        self.tasks = set()
        self.task_started = {}
        self.task_finished = {}
        self.completed.connect(self.result)
        self.catalog_path = cli.state_dir() / "catalog.json"
        self.remote, self.serial, self.polling = None, 0, False
        self.poll_generation = 0
        self.poll_serial = 0
        self.poll_started = 0.0
        self.poll_delay = POLL_INTERVAL
        self.status_failures = 0
        self.offline_streak = 0
        self._catalog_manual = False
        self._version_manual = False
        self.catalog_health = {}
        self.next_catalog_check = time.monotonic() + CATALOG_HEALTH_INTERVAL
        self.session_started_at = None
        previous = cli.load_state()
        self._log_secrets = [previous["api_key"]] if previous.get("api_key") else []
        self.session = previous.get("session") or cli.DEFAULT_SESSION
        self.pending = bool(previous.get("active"))
        self.recovery_superseded = False
        self.started = None
        self.apply_theme(self.dark)

        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.layout_.setSpacing(0)
        head, h = panel(True, "header")
        self.logo = QLabel()
        logo_pix = QPixmap(str(ROOT / "colab-logo.png"))
        if not logo_pix.isNull():
            self.logo.setPixmap(logo_pix.scaled(28, 28, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            self.logo.setFixedSize(28, 28)
            self.logo.setToolTip("Google Colab")
            self.logo.setAccessibleName("Google Colab")
            h.addWidget(self.logo)
        self.brand = label("Colab Bridge", "brand")
        h.addWidget(self.brand)
        h.addStretch()
        self.balance = label("", "balance")
        self.balance.hide()
        h.addWidget(self.balance)
        self.vm = QPushButton("VM")
        self.vm.setCursor(Qt.PointingHandCursor)
        self.vm.setMinimumWidth(72)
        self.vm_menu = QMenu(self.vm)
        self.vm.setMenu(self.vm_menu)
        card, rows = panel()
        card.setMinimumWidth(310)
        self.vm_title = label("", "strong")
        rows.addWidget(self.vm_title)
        self.vm_rows = {}
        for key in ("GPU", "VRAM", "RAM", "Disk"):
            caption, bar = label(""), QProgressBar()
            bar.setTextVisible(False)
            rows.addWidget(caption)
            rows.addWidget(bar)
            self.vm_rows[key] = caption, bar
        item = QWidgetAction(self.vm_menu)
        item.setDefaultWidget(card)
        self.vm_menu.addAction(item)
        self.vm_refresh = self.vm_menu.addAction("")
        self.vm_refresh.triggered.connect(self.poll)
        h.addWidget(self.vm)
        self.back = button(self.t("←  GPUs", "←  Gráficas"), self.back_to_gpu, "flat")
        h.addWidget(self.back)
        self.login = button(self.t("Connect Google", "Conectar Google"), lambda: self.run(["login"]))
        # Google Identity asset from developers.google.com/static/identity/images/g-logo.png
        self.login.setIcon(QIcon(str(ROOT / "google-g.png")))
        self.login.setIconSize(QSize(20, 20))
        self.login.setStyleSheet("""
            QPushButton { background: white; color: #202124; border: 1px solid #747775; border-radius: 20px; }
            QPushButton:hover { background: #edf4ff; border-color: #4285f4; }
            QPushButton:pressed { background: #d3e3fd; }
            QPushButton:disabled { background: #dedede; color: #666; }
        """)
        h.addWidget(self.login)
        self.release = button(self.t("Release GPU", "Liberar GPU"), self.down, "danger")
        h.addWidget(self.release)
        self.layout_.addWidget(head)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.layout_.addWidget(self.scroll, 1)

        # Consola de actividad del CLI (destacada, oculta hasta pulsar «Ver actividad»).
        self.console, cl = panel(False, "console")
        cl.setContentsMargins(16, 12, 16, 14)
        cl.setSpacing(8)
        chead = QHBoxLayout()
        chead.setSpacing(6)
        chead.addWidget(label(self.t("CLI ACTIVITY", "ACTIVIDAD DEL CLI"), "consoleTitle"))
        chead.addStretch()
        self.copy_log_btn = button(self.t("Copy", "Copiar"), self.copy_log, "flat")
        self.clear_log_btn = button(self.t("Clear", "Limpiar"), self.clear_log, "flat")
        chead.addWidget(self.copy_log_btn)
        chead.addWidget(self.clear_log_btn)
        cl.addLayout(chead)
        self.log = QTextEdit()
        self.log.setObjectName("log")
        self.log.setReadOnly(True)
        self.log.setFixedHeight(150)
        self.log.document().setMaximumBlockCount(1500)
        self.log.setPlaceholderText(self.t("CLI output appears here.",
                                           "Aquí aparece la salida del CLI."))
        cl.addWidget(self.log)
        self.console.hide()
        self.layout_.addWidget(self.console)

        footer, f = panel(False, "footer")
        self.alert = label("", "alert", True)
        self.alert.hide()
        f.addWidget(self.alert)
        self.progress = ActivityBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        f.addWidget(self.progress)
        self.hint = HintLabel()
        self.action = button("", self.next, "primary")
        self.action.setMaximumWidth(290)
        self.cancel = button(self.t("Cancel search", "Cancelar búsqueda"), self.stop, "stop")
        self.cancel.setMinimumWidth(170)
        self.restart_update = button(self.t("Restart now", "Reiniciar ahora"),
                                     self.restart_pending, "primary")
        self.restart_update.hide()
        self.job_time = label("00:00", "jobTime")
        self.job_time.setAlignment(Qt.AlignCenter)
        self.job_time.setMinimumWidth(84)
        self.job_time.hide()
        status_row = row(self.hint, self.job_time, self.cancel, self.restart_update, self.action)
        status_row.setStretch(0, 1)
        f.addLayout(status_row)
        self.auth = QLineEdit()
        self.auth.setEchoMode(QLineEdit.Password)
        self.auth.setPlaceholderText(self.t("Paste the Google code", "Pega el código de Google"))
        self.auth.returnPressed.connect(self.send)
        self.authbar, a = panel(True)
        a.setContentsMargins(0, 0, 0, 0)
        self.google_link = button(self.t("Open Google", "Abrir Google"), lambda: QDesktopServices.openUrl(QUrl(self.url)))
        self.send_btn = button(self.t("Send", "Enviar"), self.send)
        a.addWidget(self.google_link)
        a.addWidget(self.auth, 1)
        a.addWidget(self.send_btn)
        self.authbar.hide()
        f.addWidget(self.authbar)
        self.layout_.addWidget(footer)

        bottom = QHBoxLayout()
        bottom.setContentsMargins(28, 10, 28, 12)
        bottom.setSpacing(6)
        self.details = button(self.t("View activity", "Ver actividad"), self.toggle, "flat")
        self.help_btn = button(self.t("Step-by-step guide", "Guía paso a paso"), self.guide, "flat")
        self.options = button(self.t("Options  ▾", "Opciones  ▾"), self.open_menu, "menuBtn")
        self.options_menu = QMenu(self)
        bottom.addWidget(self.details)
        bottom.addWidget(self.help_btn)
        bottom.addStretch()
        bottom.addWidget(self.options)
        self.layout_.addLayout(bottom)

        self.build_menu()
        self.preference("dark", self.dark)
        self.output.connect(self.consume)
        self.finished.connect(self.done)
        self.found.connect(self.results)
        self.stats.connect(self.metrics)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(1000)
        self.show_page(0)
        if self.prefs.value("updates", True, type=bool) and not os.getenv("BRIDGE_OFFLINE"):
            QTimer.singleShot(100, lambda: self.check_version(True))
        if self.prefs.value("catalog", True, type=bool) and not os.getenv("BRIDGE_OFFLINE"):
            QTimer.singleShot(200, lambda: self.sync(True))
        if (previous.get("active") and previous.get("tunnel_mode") in ("ssh", "cloudflared")
                and previous.get("api_key")):
            self.hint.setText(self.t("Checking the previous session…", "Comprobando la sesión anterior…"))
            self.controls()
            self.recover(previous)
        elif previous.get("credential") and not previous.get("api_key") and previous.get("credential_error"):
            self.hint.setText(self.t(
                "Could not read the API key from the system keyring. Unlock it and reopen.",
                "No se pudo leer la clave de API del llavero. Desbloquéalo y vuelve a abrir."))
            self.error(self.t(
                "Keyring unavailable: the previous session could not be recovered automatically.",
                "Llavero no disponible: la sesión anterior no se pudo recuperar automáticamente."))
            self.pending = False
        elif self.pending or self.prefs.value("reserved", False, type=bool):
            self._probe_reason = "startup"
            self.hint.setText(self.t("Checking whether a Colab VM is active…", "Comprobando si hay una VM activa en Colab…"))
            self.probe()

    # ------------------------------------------------------------------ i18n y tema
    def t(self, en, es, gl=None):
        if self.lang == "gl":
            return gl if gl is not None else galician.TEXT.get(es, es)
        return es if self.lang == "es" else en

    def category_label(self, value):
        return self.t(CATEGORY_EN.get(value, value), value)

    def set_language(self, code):
        if code not in bridge.LANGUAGES or code == self.lang:
            return
        # Durante la busqueda de GPU se puede cambiar el idioma sin detenerla.
        if self.job and not (self.page == 0 and self.job == "reserve"):
            return
        self.lang = code
        self.prefs.setValue("lang", code)
        self.prefs.sync()
        self.apply_language()
        if self.job:
            self.retranslate_stage()
            self.controls()
            self.tick()

    def retranslate_stage(self):
        if self.job != "reserve":
            return
        now = time.monotonic()
        if getattr(self, "retry_deadline", 0) > now:
            self.stage = self.t("No capacity · Retrying in", "Sin capacidad · Nuevo intento en")
        elif self.searching_gpu:
            self.stage = self.t("Requesting GPU", "Solicitando GPU") + "  ·  " + self.searching_gpu
        else:
            self.stage = self.t("Searching for a GPU on Colab", "Buscando GPU en Colab")

    def update_vm(self, info):
        self.vm.setToolTip(self.t("VM resources", "Recursos de la VM"))
        self.vm_refresh.setText(self.t("Refresh", "Actualizar"))
        self.vm_title.setText(info.get("gpu_name") or self.t("VM resources", "Recursos de la VM"))
        for key, (caption, bar) in self.vm_rows.items():
            name = self.t("Local disk", "Disco local") if key == "Disk" else key
            try:
                if key == "GPU":
                    used, total = float(info["utilization"]), 100
                    detail = f"{used:g} %"
                else:
                    if key == "VRAM":
                        total = info["vram_gib"]
                        used = max(0, total - info["free_gib"])
                    else:
                        total = info[key.lower() + "_total"] / 2**30
                        used = info[key.lower() + "_used"] / 2**30
                    detail = f"{used:.1f} / {total:.1f} GiB"
                percent = round(100 * used / total)
            except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError):
                detail, percent = "—", 0
            caption.setText(f"{name}    {detail}")
            bar.setAccessibleName(name)
            bar.setValue(min(100, max(0, percent)))
            bar.setVisible(detail != "—")

    def notify_gpu_found(self, info):
        name = (info or {}).get("gpu_name") or "GPU"
        if self.prefs.value("notify_gpu", True, type=bool):
            try:
                notification_sound()
            except Exception:
                pass
            QApplication.alert(self, 0)
        self.hint.setText(self.t(
            f"GPU found: {name} · choose a model",
            f"GPU encontrada: {name} · elige un modelo",
            f"GPU atopada: {name} · escolle un modelo"))

    def refresh_balance(self):
        self.balance.setText(bridge.usage(getattr(self, "usage_raw", ""), self.lang, compact=True))
        self.balance.setToolTip(self.t("Hourly usage across all Colab sessions",
                                       "Consumo por hora de todas las sesiones de Colab"))
        self.balance.setVisible(self.width() > 880 and bool(self.balance.text()))

    def apply_language(self):
        self.update_vm(self.info or {})
        self.refresh_balance()
        self.back.setText(self.t("←  GPUs", "←  Gráficas"))
        self.release.setText(self.t("Release GPU", "Liberar GPU"))
        self.restart_update.setText(self.t("Restart now", "Reiniciar ahora"))
        self.login.setText(self.t("Google connected", "Google conectado") if self.google_connected
                           else self.t("Connect Google", "Conectar Google"))
        self.cancel.setText(self.t("Cancel search", "Cancelar búsqueda"))
        self.auth.setPlaceholderText(self.t("Paste the Google code", "Pega el código de Google"))
        self.google_link.setText(self.t("Open Google", "Abrir Google"))
        self.send_btn.setText(self.t("Send", "Enviar"))
        self.details.setText(self.t("Hide activity", "Ocultar actividad") if self.console.isVisible()
                             else self.t("View activity", "Ver actividad"))
        self.help_btn.setText(self.t("Step-by-step guide", "Guía paso a paso"))
        self.options.setText(self.t("Options  ▾", "Opciones  ▾"))
        self.copy_log_btn.setText(self.t("Copy", "Copiar"))
        self.clear_log_btn.setText(self.t("Clear", "Limpiar"))
        self.log.setPlaceholderText(self.t("CLI output appears here.",
                                           "Aquí aparece la salida del CLI."))
        self.build_menu()
        self.show_page(self.page)
        if self.job:
            self.controls()

    def preference(self, key, value):
        self.prefs.setValue(key, value)
        self.prefs.sync()
        if key == "dark":
            self.apply_theme(value)

    def apply_theme(self, dark):
        global _DARK
        self.dark = bool(dark)
        _DARK = self.dark
        self.setProperty("dark", self.dark)
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_style())
        for widget in self.findChildren(QWidget):
            widget.update()

    def build_menu(self):
        self.options_menu.clear()
        self.job_actions = []
        for text, cmd in [(self.t("Status", "Estado"), "status"), (self.t("Logs", "Registros"), "logs"),
                          (self.t("Configure OpenCode", "Configurar OpenCode"), "configure"),
                          (self.t("Diagnostics", "Diagnóstico"), "doctor"), (self.t("Prepare", "Preparar"), "setup")]:
            action = self.options_menu.addAction(text, lambda checked=False, c=cmd: self.extra(c))
            self.job_actions.append(action)
        self.config_action = self.job_actions[2]
        self.options_menu.addSeparator()
        for text, key, default in [(self.t("Dark theme", "Tema oscuro"), "dark", True),
                                   (self.t("Release GPU on close", "Liberar GPU al cerrar"), "auto_down", False),
                                   (self.t("Notify when GPU is found", "Avisar al encontrar GPU",
                                           "Avisar ao atopar GPU"), "notify_gpu", True),
                                   (self.t("Reconnect SSH", "Reconectar SSH"), "reconnect", True),
                                   (self.t("Check for updates on launch", "Buscar versiones al abrir"), "updates", True),
                                   (self.t("Refresh catalog on launch", "Actualizar catálogo al abrir"), "catalog", True)]:
            action = self.options_menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(self.prefs.value(key, default, type=bool))
            action.toggled.connect(lambda checked, k=key: self.preference(k, checked))
        self.options_menu.addSeparator()
        self.language_menu = self.options_menu.addMenu(self.t("Language", "Idioma"))
        group = QActionGroup(self.language_menu)
        group.setExclusive(True)
        for code, name in bridge.LANGUAGES.items():
            action = self.language_menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(code == self.lang)
            group.addAction(action)
            action.triggered.connect(lambda checked=False, c=code: self.set_language(c))
        self.options_menu.addAction(self.t("Refresh catalog now", "Actualizar catálogo ahora"), lambda: self.sync(False))
        self.options_menu.addAction(self.t("Check for updates now", "Buscar actualizaciones ahora"), lambda: self.check_version(False))
        self.sync_menu_state()

    def sync_menu_state(self):
        busy = bool(getattr(self, "job", None))
        for action in getattr(self, "job_actions", []):
            action.setEnabled(not busy)
        if hasattr(self, "config_action"):
            self.config_action.setEnabled(not busy and not getattr(self, "api_only", False))
        if hasattr(self, "language_menu"):
            allow_language = (not busy) or (getattr(self, "page", None) == 0 and self.job == "reserve")
            self.language_menu.setEnabled(allow_language)

    def open_menu(self):
        self.sync_menu_state()
        self.options_menu.exec(self.options.mapToGlobal(QPoint(0, self.options.height() + 4)))

    # ------------------------------------------------------------------ guía y segunda plano
    def choose_client(self, name):
        if name not in bridge.CLIENTS:
            return
        self.client = name
        self.api_only = name not in ("T3 Code", "OpenCode")
        self.tip.setText(bridge.client_text(name, self.lang))
        self.controls()

    def guide_stage(self, app=False):
        if self.page == 0:
            return 1 if self.google_connected else 0
        if self.page == 1:
            return 2
        return 4 if app else 3

    def guide_html(self, title, steps, active, expanded=None):
        c = colors()
        arrow = "▶ " + self.t("You are here", "Estás aquí")
        cards = []
        for i, (step_title, body) in enumerate(steps):
            is_active = i == active
            bg = c["guide_accent_card"] if is_active else c["guide_card"]
            bar = c["accent"] if is_active else c["guide_border"]
            badge = (f'<span style="color:{c["accent"]}; font-size:11px; font-weight:700;">&nbsp;&nbsp;{arrow}</span>'
                     if is_active else "")
            heading = f"{i + 1}. {html.escape(step_title)}"
            if expanded is not None:
                marker = "−" if expanded == i else "+"
                heading = f'<a style="color:{c["guide_text"]}; text-decoration:none" href="step:{i}">{marker} &nbsp; {heading}</a>'
                if expanded != i:
                    body = ""
            cards.append(
                f'<table width="100%" cellspacing="0" cellpadding="12" border="0" bgcolor="{bg}">'
                f'<tr><td width="4" bgcolor="{bar}"></td><td>'
                f'<div style="font-size:15px; font-weight:700; color:{c["guide_text"]};">{heading}{badge}</div>'
                f'<div style="font-size:13px; color:{c["guide_muted"]}; margin-top:5px;">{html.escape(body)}</div>'
                f'</td></tr></table>'
                f'<p style="margin:0; font-size:9px;">&nbsp;</p>')
        return (f'<html><body style="color:{c["guide_text"]}; font-family:\'Segoe UI\'; margin:6px;">'
                f'<div style="font-size:19px; font-weight:700; color:{c["guide_hi"]}; margin-bottom:10px;">{html.escape(title)}</div>'
                + "".join(cards) + "</body></html>")

    def show_first_run_guide(self):
        if self.isVisible() and not self.prefs.value("app_guide_seen", False, type=bool):
            self.guide()

    def guide(self):
        dialog = QDialog(self)
        dialog.setWindowTitle(self.t("Step-by-step guide · Where you step in", "Guía paso a paso · Cuándo intervienes tú"))
        screen = QApplication.primaryScreen()
        available = screen.availableGeometry() if screen else None
        dialog.resize(720, max(520, min(800, (available.height() if available else 800) - 100)))
        dialog.setMinimumSize(540, 480)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(12)
        layout.addWidget(label(self.t("Choose a guide", "Elige una guía"), "section"))
        picker = Select()
        picker.setAccessibleName(self.t("Guide", "Guía"))
        picker.setMinimumContentsLength(26)
        picker.addItem(self.t("The app · Colab Bridge", "La aplicación · Colab Bridge"), "__app__")
        for name in bridge.CLIENTS:
            picker.addItem(self.t("Connect: ", "Conectar: ") + name, name)
        layout.addWidget(picker)
        body = QTextBrowser()
        body.setObjectName("guideBody")
        layout.addWidget(body, 1)
        def display(index=None):
            key = picker.currentData()
            if key == "__app__":
                steps = bridge.app_steps(self.lang)
                title = self.t("Using Colab Bridge", "Uso de Colab Bridge")
                active = self.guide_stage(app=True)
            else:
                steps = bridge.client_steps(key, self.lang)
                title = self.t("Connecting ", "Conectar ") + key
                active = self.guide_stage()
            # Todas las secciones se muestran ya desplegadas, sin tener que pulsar cada paso.
            body.setHtml(self.guide_html(title, steps, active))

        picker.currentIndexChanged.connect(display)
        display()
        layout.addWidget(button(self.t("Got it", "Entendido"), dialog.accept, "primary"))
        self.prefs.setValue("app_guide_seen", True)
        self.prefs.sync()
        dialog.exec()

    def background(self, kind, fn):
        if kind in self.tasks:
            return False
        self.tasks.add(kind)
        self.task_started[kind] = time.monotonic()
        self.task_finished.pop(kind, None)
        def worker():
            data = None
            try:
                data = fn()
            except Exception as exc:
                data = exc
            finally:
                self.task_finished[kind] = True
                self.completed.emit(kind, data)
        threading.Thread(target=worker, daemon=True).start()
        return True

    def sync(self, silent):
        if not silent:
            self._catalog_manual = True
        self.background("catalog", lambda: bridge.sync_catalog(self.catalog_path))

    def check_version(self, silent):
        if not silent:
            self._version_manual = True
        self.background("version", lambda: bridge.latest(cli.VERSION))

    def check_catalog_health(self):
        if os.getenv("BRIDGE_OFFLINE"):
            return
        self.background("catalog-health", lambda: catalog_head_check(self.catalog_path))

    def _restart_blocked(self):
        active_server = isinstance(self.info, dict) and self.info.get("server_running")
        return bool(self.job or self.pending or active_server)

    def restart_pending(self):
        if self.pending_restart is not None:
            self.restart(self.pending_restart)

    def restart(self, executable):
        executable = Path(executable)
        self.pending_restart = executable
        if self._restart_blocked():
            self.error(self.t("Update installed. Release the active session before restarting.",
                              "Actualización instalada. Libera la sesión activa antes de reiniciar."))
            self.controls()
            return
        command = bridge.restart_script(executable, os.getpid())
        try:
            started = QProcess.startDetached("powershell.exe", [
                "-NoProfile", "-WindowStyle", "Hidden", "-Command", command])
        except Exception as exc:
            self.error(str(exc))
            self.controls()
            return
        if not started:
            self.error(self.t("Could not restart the updated application.",
                              "No se pudo reiniciar la aplicación actualizada."))
            self.controls()
            return
        self.hint.setText(self.t("Update installed. Restarting…", "Actualización instalada. Reiniciando…"))
        QApplication.quit()

    def probe(self):
        """Comprueba en segundo plano si la sesión existe de verdad en Colab."""
        def check():
            try:
                exe = cli.colab_exe()
                if not exe.exists():
                    return None
                res = cli.run_capture(cli.colab_command(exe, "sessions"), env=cli.colab_env(), timeout=30)
                if res.returncode:
                    return None
                return cli.parse_sessions(res.stdout)
            except Exception:
                return None
        self.background("probe", check)

    def recover(self, st):
        def check():
            exe = cli.colab_exe()
            if not exe.exists():
                raise ValueError(self.t("The Colab client is missing.", "Falta el cliente de Colab."))
            res = cli.run_capture(cli.colab_command(exe, "sessions"), env=cli.colab_env(), timeout=30)
            if res.returncode or st["session"] not in cli.parse_sessions(res.stdout):
                raise ValueError(self.t("Could not confirm the previous session. Check Status in Options.",
                                        "No se pudo confirmar la sesión anterior. Comprueba Estado en Opciones."))
            _, _, info = cli.run_remote(cli.REMOTE_AGENT, st["session"], {"action": "status"}, exe, timeout=45, echo=False)
            if not info or not info.get("ok") or not info.get("server_running") or st.get("resolved_model_id") not in info.get("model_ids", []):
                raise ValueError(self.t("Choose a model again on the active VM.", "Vuelve a elegir un modelo en la VM activa."))
            return st, info, cli.check_endpoint(st["tunnel_url"], st["api_key"], st["alias"])["ok"]
        self.background("recover", check)

    # ------------------------------------------------------------------ actividad
    def append_log(self, text):
        # A URL can span several reads from the child process.
        lines = (self.log_pending + text).split("\n")
        self.log_pending = lines.pop()
        secrets = list(getattr(self, "_log_secrets", []) or [])
        connection = getattr(self, "connection", None)
        if isinstance(connection, dict) and connection.get("api_key"):
            secrets.append(connection["api_key"])
        for line in lines:
            if not self.discard_log_line:
                self._insert_log_line(self.mask_log(line, secrets) if len(line) <= 16384 else
                                      self.t("[Long line omitted]", "[Línea larga omitida]"))
            self.discard_log_line = False
        if self.discard_log_line or len(self.log_pending) > 16384:
            if not self.discard_log_line:
                self._insert_log_line(self.t("[Long line omitted]", "[Línea larga omitida]"))
            self.log_pending = ""
            self.discard_log_line = True

    @staticmethod
    def mask_log(text, secrets=()):
        redacted = backends.redact(text, secrets)
        return re.sub(r"https://accounts\.google\.com/\S+", "[Google OAuth]", redacted)

    def _insert_log_line(self, line):
        c = colors()
        role = "log_dim"
        clean = line.rstrip("\r")
        for pattern, tint in LOG_RULES:
            if pattern.search(clean):
                role = tint
                break
        cursor = self.log.textCursor()
        cursor.movePosition(QTextCursor.End)
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(c[role]))
        cursor.insertText(clean + "\n", fmt)
        self.log.setTextCursor(cursor)
        self.log.ensureCursorVisible()

    def clear_log(self):
        self.log.clear()
        self.discard_log_line |= bool(self.log_pending)
        self.log_pending = ""

    def copy_log(self):
        QApplication.clipboard().setText(self.log.toPlainText())
        self.hint.setText(self.t("Activity copied to the clipboard.", "Actividad copiada al portapapeles."))

    def toggle(self):
        self.console.setVisible(not self.console.isVisible())
        self.details.setText(self.t("Hide activity", "Ocultar actividad") if self.console.isVisible()
                             else self.t("View activity", "Ver actividad"))
        if self.console.isVisible():
            self.log.ensureCursorVisible()

    def extra(self, cmd):
        if not self.console.isVisible():
            self.toggle()
        self.run([cmd])

    # ------------------------------------------------------------------ resultado de tareas
    def result(self, kind, data):
        self.tasks.discard(kind)
        self.task_started.pop(kind, None)
        self.task_finished.pop(kind, None)
        if kind == "recover":
            if self.recovery_superseded or self.job or self.page != 0:
                return
            if isinstance(data, Exception):
                self._probe_reason = "recovery"
                self.probe()
        if kind == "probe":
            self.handle_probe(data if isinstance(data, dict) else None)
            return
        if kind == "chat":
            self.chat_send.setEnabled(True)
            if isinstance(data, Exception):
                self.history.appendPlainText(self.t("Chat error. Check the connection and try again.",
                                                    "Error de chat. Comprueba la conexión y vuelve a intentarlo."))
                return
            reply, speed = data
            self.history.appendPlainText(self.t("Model", "Modelo") + " · " + reply)
            self.transcript.extend([{"role": "user", "content": self.last_question},
                                    {"role": "assistant", "content": reply}])
            self.transcript = self.transcript[-12:]
            if speed:
                self.set_speed(f"{speed:.1f}", "chat")
            return
        if isinstance(data, Exception):
            if kind in ("catalog", "version"):
                if kind == "catalog":
                    manual = self._catalog_manual
                    self._catalog_manual = False
                else:
                    manual = self._version_manual
                    self._version_manual = False
                if manual:
                    self.error(str(data))
                return
            self.error(str(data))
            return
        if kind == "recover":
            st, self.info, online = data
            self.client = st.get("client", "T3 Code")
            if self.client not in bridge.CLIENTS:
                self.client = "T3 Code"
            self.api_only = self.client not in ("OpenCode", "T3 Code")
            self.session_started_at = st.get("session_started_at")
            info_for_age = self.info or {}
            if not self.session_started_at and info_for_age.get("uptime_seconds") is not None:
                try:
                    self.session_started_at = time.time() - max(0.0, float(info_for_age["uptime_seconds"]))
                except (TypeError, ValueError):
                    self.session_started_at = None
            age = 0.0
            if self.session_started_at:
                try:
                    age = max(0.0, time.time() - float(self.session_started_at))
                except (TypeError, ValueError):
                    age = 0.0
            self.started = time.monotonic() - age
            self.status_failures = 0
            self.offline_streak = 0
            self.selected = (models.Model(st["display_name"], st["repo"], st["model_file"], "Recuperado", 0, 0, st["context"]), st["context"])
            self.buffer = "TOOLS=ok" if st.get("tools_ok") else ""
            self.pending = True
            self.show_page(2)
            self.hint.setText(self.t("Session recovered. ", "Sesión recuperada. ") + bridge.client_text(self.client, self.lang))
            if not online:
                self.server_label.setText(self.t("Tunnel not confirmed", "Túnel sin confirmar"))
                if self.prefs.value("reconnect", True, type=bool):
                    self.run(["reconnect"])
        elif kind == "catalog":
            manual = self._catalog_manual
            self._catalog_manual = False
            if manual:
                if self.page == 1 and self.remote is None and not self.job:
                    self.refresh()
                if not self.job:
                    self.hint.setText(self.t("Catalog updated", "Catálogo actualizado") + f" · {data} " + self.t("profiles.", "perfiles."))
            self.check_catalog_health()
        elif kind == "catalog-health":
            report = data if isinstance(data, dict) else {"missing": [], "unverified": []}
            self.catalog_health = report
            if not self.job and self.page == 1:
                if report.get("missing"):
                    self.hint.setText(self.t(
                        "Some catalog files returned 404. Refresh the catalog or pick another model.",
                        "Algunos archivos del catálogo devuelven 404. Actualiza el catálogo o elige otro modelo."))
                elif report.get("unverified"):
                    self.hint.setText(self.t(
                        "Could not verify some catalog files (network or access). Try again later.",
                        "No se pudieron verificar algunos archivos del catálogo (red o acceso). Inténtalo más tarde."))
        elif kind == "version":
            manual = self._version_manual
            self._version_manual = False
            if data and not self.job:
                if os.name != "nt":
                    QDesktopServices.openUrl(QUrl("https://github.com/" + bridge.REPO + "/releases/latest"))
                elif QMessageBox.question(self, self.t("New version", "Nueva versión"),
                                          self.t(f"Install {data['tag_name']} automatically and restart?",
                                                 f"Instalar {data['tag_name']} automáticamente y reiniciar?",
                                                 f"¿Instalar {data['tag_name']} automaticamente e reiniciar?")) == QMessageBox.Yes:
                    self.hint.setText(self.t("Installing update…", "Instalando actualización…"))
                    self.background("download", lambda: bridge.install_and_activate(data))
            elif manual:
                if not self.job:
                    self.hint.setText(self.t("You are up to date · ", "Estás al día · ") + cli.VERSION)
        elif kind == "download":
            self.pending_restart = Path(data)
            self.restart(self.pending_restart)

    def _mark_vm_lost(self):
        """Limpia una sesion/VM muerta y vuelve a la pagina de busqueda de GPU."""
        try:
            st = cli.load_state()
            if isinstance(st, dict) and st.get("session") == self.session:
                if st.get("tunnel_mode") == "ssh":
                    try:
                        cli.stop_local_tunnel(st)
                    except Exception:
                        pass
                st.update({"active": False, "tunnel_url": None, "tunnel_pid": None,
                           "updated_at": cli._utc_now()})
                cli.save_state(st)
        except Exception:
            pass
        self.info = None
        self.pending = False
        self.connection = {}
        self.set_reserved(False)
        self.status_failures = 0
        self.offline_streak = 0
        self.poll_generation += 1
        self.poll_serial += 1
        self.polling = False
        self.next_poll = 0
        if self.page != 0:
            self.show_page(0)
        self.hint.setText(self.t(
            "The Colab VM is no longer active. Search for a GPU again.",
            "La VM de Colab ya no está activa. Vuelve a buscar una GPU."))
        self.controls()

    def handle_probe(self, sessions):
        if self.job:
            return
        reason, job = self._probe_reason, self._probe_job
        self._probe_reason = ""
        if sessions is None:
            if self.page != 0 or self.info:
                if reason in ("status_failures", "dead_vm"):
                    self._mark_vm_lost()
                return
            if not self.has_gpu():
                self.set_reserved(False)
                if reason == "after_failure":
                    self.alert.hide()
                self.hint.setText(self.t("Could not check sessions. Open Options → Status.",
                                         "No se pudieron consultar las sesiones. Abre Opciones → Estado."))
            return
        active = self.session in sessions
        if active:
            if self.page == 0:
                self.set_reserved(True)
                if not self.info:
                    self.alert.hide()
                    self.hint.setText(self.t(
                        f"VM '{self.session}' active. Find GPU reuses it; Release GPU stops it.",
                        f"VM '{self.session}' activa. Buscar GPU la reutiliza; Liberar GPU la detiene.",
                        f"VM '{self.session}' activa. Buscar GPU reutilízaa; Liberar GPU deteráa."))
            else:
                self.set_reserved(True)
                self.status_failures = 0
            return
        if self.page != 0 or self.info:
            self._mark_vm_lost()
            if reason == "after_failure" and job == "up":
                self.hint.setText(self.t(
                    "The operation failed and no Colab VM is active. Fix the issue and try again.",
                    "La operación falló y no hay ninguna VM activa en Colab. Corrige el problema e inténtalo de nuevo."))
            return
        self.set_reserved(False)
        self.alert.hide()
        if reason == "after_failure":
            self.hint.setText(self.t(
                "No active Colab VM remains. You can search again whenever you want." if job != "up" else
                "The operation failed and no Colab VM is active. Fix the issue and try again.",
                "No queda ninguna VM activa en Colab. Puedes volver a buscar cuando quieras." if job != "up" else
                "La operación falló y no hay ninguna VM activa en Colab. Corrige el problema e inténtalo de nuevo."))
        else:
            self.hint.setText(self.intro_hint())

    # ------------------------------------------------------------------ chat
    def chat(self):
        if "chat" in self.tasks:
            return self.chat_dialog.show()
        dialog = self.chat_dialog = QDialog(self)
        dialog.setWindowTitle(self.t("Chat test · ", "Prueba de chat · ") + self.client)
        dialog.resize(580, 440)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        self.history = QPlainTextEdit()
        self.history.setReadOnly(True)
        for msg in self.transcript:
            role = self.t("You", "Tú") if msg["role"] == "user" else self.t("Model", "Modelo")
            self.history.appendPlainText(role + " · " + msg["content"])
        layout.addWidget(self.history)
        question = QLineEdit()
        question.setPlaceholderText(self.t("Message for the Colab VM", "Mensaje para la VM de Colab"))
        def submit():
            if not question.text().strip() or "chat" in self.tasks:
                return
            self.last_question = question.text().strip()
            self.history.appendPlainText(self.t("You", "Tú") + " · " + self.last_question)
            question.clear()
            self.chat_send.setEnabled(False)
            st = self.connection
            payload = {"messages": self.transcript + [{"role": "user", "content": self.last_question}],
                       "model": st["resolved_model_id"], "max_tokens": 1024, "stream": False}
            def send():
                status, body, _ = cli.http_json(st["tunnel_url"].rstrip("/") + "/chat/completions", st["api_key"], timeout=240, method="POST", payload=payload)
                if status != 200:
                    raise ValueError(self.t("Chat got no response", "Chat sin respuesta"))
                reply = body["choices"][0]["message"]["content"]
                if not reply:
                    raise ValueError(self.t("Empty response", "Respuesta vacía"))
                return reply, (body.get("timings") or {}).get("predicted_per_second")
            self.background("chat", send)
        self.chat_send = button(self.t("Send", "Enviar"), submit, "primary")
        question.returnPressed.connect(submit)
        layout.addLayout(row(question, self.chat_send))
        dialog.exec()

    # ------------------------------------------------------------------ páginas
    def gpu_options(self):
        return [(self.t(g[0], g[1]), g[2], g[3]) for g in GPU_OPTIONS]

    def intro_hint(self):
        return self.t("Connect Google. Colab units required.",
                      "Conecta Google. Necesitas saldo de Colab.")

    def show_page(self, page):
        self.serial += 1
        self.page = page
        self.update_vm(self.info or {})
        self.tiles = []
        self.opt_panel = None
        self.alert.hide()
        self.body = QWidget()
        self.body.setObjectName("body")
        self.box = QVBoxLayout(self.body)
        self.box.setContentsMargins(36, 18, 36, 18)
        self.box.setSpacing(12)
        self.scroll.setWidget(self.body)
        steps = self.steps = QHBoxLayout()
        steps.setSpacing(10)
        step_names = ([self.t("GPU", "Gráfica"), self.t("Model", "Modelo"), self.t("Connection", "Conexión")])
        for i, text in enumerate(step_names):
            role = "pillActive" if i == page else "pill"
            steps.addWidget(label(("✓  " if i < page else f"0{i + 1}   ") + text, role))
            if i < 2:
                line = QFrame()
                line.setObjectName("connector")
                line.setFixedHeight(1)
                steps.addWidget(line, 1)
        self.box.addLayout(steps)
        header = QVBoxLayout()
        header.setSpacing(4)
        header.addWidget(label([self.t("GOOGLE COLAB", "GOOGLE COLAB"),
                                self.t("CONNECTED MACHINE", "MÁQUINA CONECTADA"),
                                "MULTI-ENGINE   /   SSH"][page], "tag"))
        header.addWidget(label([self.t("Choose your GPU", "Elige tu gráfica"),
                                self.t("Choose a model", "Elige un modelo"),
                                self.t("Your session", "Tu sesión")][page], "title"))
        self.subtitle = label(self.t("Pick a GPU or try several in order.",
                                     "Elige una GPU o prueba varias en orden."), "small", True)
        header.addWidget(self.subtitle)
        top = QHBoxLayout()
        top.setSpacing(18)
        top.addLayout(header, 1)
        self.art = Chip()
        top.addWidget(self.art, 0, Qt.AlignTop)
        self.box.addLayout(top)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(12)
        self.action.setText([self.t("Find GPU   →", "Buscar GPU   →"),
                             self.t("Install & connect   →", "Instalar y conectar   →"),
                             self.t("Open T3 Code   ↗", "Abrir T3 Code   ↗")][page])
        if page == 0:
            self.gpu_page()
        elif page == 1:
            self.model_page()
        else:
            self.connected()
        self.box.addStretch()
        self.controls()
        self.reflow()
        self.scroll.verticalScrollBar().setValue(0)

    def gpu_page(self):
        self.box.addLayout(self.grid)
        options = self.gpu_options()
        selected = min(self.gpu, len(options) - 1)
        for i, (name, mem, value) in enumerate(options):
            badge = self.t("FLEXIBLE SELECTION", "SELECCIÓN FLEXIBLE") if not i else "NVIDIA"
            tile = Tile(name, mem + self.t(" VRAM", " de VRAM"), [12, 10, 10, 12, 3, 2][i], badge)
            tile.gpu_value = value
            tile.clicked.connect(lambda checked=False, n=i: self.pick(n))
            self.tiles.append(tile)
        self.pick(selected, force=True)
        self.mark_searching_tiles()
        opt, l = panel()
        self.opt_panel = opt
        cells = self.gpu_cells = QHBoxLayout()
        cells.setSpacing(24)
        wait_cell = QVBoxLayout()
        wait_cell.setSpacing(8)
        wait_cell.addWidget(label(self.t("Maximum wait", "Espera máxima"), "section"))
        self.wait = WaitCombo()
        self.wait.setAccessibleName(self.t("Maximum wait", "Espera máxima"))
        self.wait.setCurrentText(getattr(self, "last_wait", "3h"))
        self.ram = QCheckBox(self.t("Extended RAM", "RAM ampliada"))
        self.ram.setChecked(getattr(self, "last_ram", False))
        self.ram.setEnabled(True)
        wr = QHBoxLayout()
        wr.setSpacing(12)
        wr.addWidget(self.wait)
        wr.addWidget(self.ram)
        wr.addStretch()
        wait_cell.addLayout(wr)
        conn_cell = QVBoxLayout()
        conn_cell.setSpacing(8)
        conn_cell.addWidget(label(self.t("Connection", "Conexión"), "section"))
        self.destination = Select(list(bridge.CLIENTS), self.t("Connection", "Conexión"))
        self.destination.setCurrentText(self.client)
        self.destination.setMinimumContentsLength(8)
        self.destination.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.destination.currentTextChanged.connect(self.choose_client)
        conn_cell.addWidget(self.destination)
        cells.addLayout(wait_cell, 1)
        cells.addLayout(conn_cell, 1)
        l.addLayout(cells)
        self.tip = label(bridge.client_text(self.client, self.lang), "small", True)
        l.addWidget(self.tip)
        self.drive = QCheckBox(self.t("Keep models in Google Drive", "Conservar modelos en Google Drive"))
        self.drive.setChecked(bool(getattr(self, "use_drive", False)))
        self.drive.setToolTip(self.t(
            "Optional cache in MyDrive/ColabBridge/models.",
            "Caché opcional en MyDrive/ColabBridge/models."))
        l.addWidget(self.drive)
        note = (self.t(f"Session '{self.session}' uses units once assigned; reused if it already exists.",
                       f"La sesión {self.session} consume unidades al asignarse; se reutiliza si ya existe.",
                       f"A sesión {self.session} consume unidades ao asignarse; reutilízase se xa existe."))
        self.session_note = label(note, "small", True)
        l.addWidget(self.session_note)
        self.automatic = QCheckBox(self.t("Auto-install the suggested model", "Instalar solo el modelo sugerido"))
        self.automatic.setChecked(bool(getattr(self, "install_auto", False)))
        self.automatic.setToolTip(self.t(
            "Installs the first compatible model directly.",
            "Instala directamente el primer modelo compatible."))
        l.addWidget(self.automatic)
        self.box.addWidget(opt)
        self.hint.setText(self.intro_hint())

    def pick(self, n, force=False):
        if self.job and not force:
            return
        self.gpu = n
        for i, t in enumerate(self.tiles):
            t.setChecked(i == n)
        name = self.gpu_options()[n][0]
        if n == 0:
            self.subtitle.setText(self.t("Tries A100, H100 and G4 in order.",
                                         "Prueba A100, H100 y G4 en orden."))
        else:
            self.subtitle.setText(self.t(f"Requests {name}; real VRAM is checked.",
                                         f"Solicita {name}; se comprueba la VRAM real.",
                                         f"Solicita {name}; compróbase a VRAM real."))

    def sync_gpu_from_info(self, info):
        """Alinea la seleccion del menu con la GPU real asignada por Colab."""
        index = gpu_index_for_name((info or {}).get("gpu_name"))
        if index is None or not (0 <= index < len(GPU_OPTIONS)):
            return
        self.gpu = index
        self.prefs.setValue("gpu", GPU_OPTIONS[index][3])
        self.prefs.sync()
        for i, tile in enumerate(getattr(self, "tiles", [])):
            if hasattr(tile, "setChecked"):
                tile.setChecked(i == index)

    def set_searching_gpu(self, value):
        """Marca en las tarjetas la GPU que se esta solicitando ahora mismo."""
        self.searching_gpu = value
        self.mark_searching_tiles()

    def mark_searching_tiles(self):
        label = self.t("SEARCHING…", "BUSCANDO…")
        for tile in self.tiles:
            value = getattr(tile, "gpu_value", None)
            tile.set_searching(bool(value and value == self.searching_gpu and self.job == "reserve"), label)

    def model_page(self):
        self.selected = None
        self.remote = None
        self.subtitle.setText(f"{self.info['gpu_name']}   ·   {self.available():.1f} GiB " +
                              self.t("estimated", "estimados"))
        self.quant = Select(["Q4_K_M", "Q6_K"], self.t("Quantization", "Cuantización"))
        self.context = Select(["Auto", "4096", "8192", "16384", "32768", "65536", "131072",
                               "262144", "524288", "1048576"],
                              self.t("Context", "Contexto"))
        self.backend = Select()
        self.backend.add_option(self.t("Engine: Automatic", "Motor: Automático"), "auto")
        for motor in backends.BACKENDS.values():
            if motor.available:
                self.backend.add_option(motor.label, motor.id)
        self.backend.setAccessibleName(self.t("Engine", "Motor"))
        self.category = Select()
        for en, es, value in CATEGORIES:
            self.category.add_option(self.t(en, es), value)
        self.category.setAccessibleName(self.t("Category", "Categoría"))
        self.vision = QCheckBox(self.t("Vision", "Visión"))
        self.vision.setChecked(True)
        self.fits_only = QCheckBox(self.t("Fits in VRAM", "Cabe en VRAM"))
        filters = QGridLayout()
        filters.setHorizontalSpacing(10)
        filters.setVerticalSpacing(10)
        filters.addWidget(self.category, 0, 0)
        filters.addWidget(self.quant, 0, 1)
        filters.addWidget(self.vision, 0, 2)
        filters.addWidget(label(self.t("Context", "Contexto"), "section"), 1, 0, Qt.AlignLeft)
        filters.addWidget(self.context, 1, 1, Qt.AlignLeft)
        filters.addWidget(self.backend, 1, 2)
        filters.addWidget(self.fits_only, 2, 2)
        filters.setColumnStretch(0, 1)
        filters.setColumnStretch(1, 1)
        filters.setColumnStretch(2, 0)
        self.box.addLayout(filters)
        self.query = QLineEdit()
        self.query.setPlaceholderText(self.t("Hugging Face search or GGUF/Safetensors repo URL",
                                             "Buscar en Hugging Face o URL GGUF/Safetensors"))
        self.query.returnPressed.connect(self.lookup)
        more = button(self.t("More models", "Más modelos"), lambda: None)
        menu = QMenu(more)
        for repo in models.EXTRA_REPOS:
            name = repo.split("/")[1].removesuffix("-GGUF").replace("-", " ")
            menu.addAction(name, lambda checked=False, r=repo: self.open_repo(r))
        more.setMenu(menu)
        self.box.addLayout(row(self.query, button(self.t("Search", "Buscar"), self.lookup),
                               button(self.t("Catalog", "Catálogo"), self.reset)))
        self.note = label("", "small", True)
        self.box.addLayout(row(self.note, more))
        self.box.addLayout(self.grid)
        for w in [self.quant, self.context, self.category, self.backend]:
            w.currentIndexChanged.connect(self.refresh)
        self.vision.toggled.connect(self.refresh)
        self.fits_only.toggled.connect(self.refresh)
        self.refresh()

    def available(self):
        return self.info["vram_gib"] if self.info.get("server_running") else self.info.get("free_gib") or 0

    def reset(self):
        self.serial += 1
        self.remote = None
        self.query.clear()
        self.refresh()

    def lookup(self):
        query = self.query.text().strip()
        if not query:
            return self.reset()
        self.serial += 1
        serial = self.serial
        self.remote = []  # Empty external results must never fall back to a local model.
        self.refresh()
        self.note.setText(self.t("Querying Hugging Face…", "Consultando Hugging Face…"))
        def fetch():
            try:
                data = models.search(query)
            except Exception as exc:
                data = str(exc)
            self.found.emit(serial, data)
        threading.Thread(target=fetch, daemon=True).start()

    def results(self, serial, data):
        if serial != self.serial or self.page != 1 or self.job:
            return
        if isinstance(data, str) or not data:
            self.remote = []
            self.refresh()
            self.note.setText(self.t("No complete public model found. Check the search or connection.",
                                     "Sin modelo público completo. Revisa la búsqueda o la conexión."))
            return
        self.remote = data
        self.refresh()

    def refresh(self):
        for tile in self.tiles:
            if hasattr(tile, "info_button"):
                tile.info_button.hide()
                self.grid.removeWidget(tile.info_button)
                tile.info_button.deleteLater()
            self.grid.removeWidget(tile)
            tile.hide()
            tile.deleteLater()
        self.tiles = []
        self.selected = None
        self.action.setEnabled(False)
        if self.remote == []:
            self.hint.setText(self.t("Search again or return to the catalog.",
                                     "Repite la búsqueda o vuelve al catálogo."))
            return
        self.hint.setText(self.t("Select a model that fits in the GPU.", "Selecciona un modelo que quepa en la GPU."))
        self.quant.setEnabled(not self.remote and self.backend.currentData() in ("auto", "llamacpp"))
        self.category.setEnabled(not self.remote)
        self.note.setText(self.t("Estimated VRAM with cache and margin. Compatibility is checked on install.",
                                 "VRAM estimada con caché y margen. Compatibilidad comprobada al instalar.")
                         if not self.remote else
                         self.t("External results, unverified. Unknown architectures are incompatible. Check the license.",
                                "Resultados externos sin validar. Arquitecturas desconocidas incompatibles. Revisa la licencia."))
        browsing_repos = bool(self.remote and isinstance(self.remote[0], str))
        self.fits_only.setEnabled(not browsing_repos)
        if browsing_repos:
            for repo in self.remote:
                t = Tile(repo.split("/")[-1], repo.split("/")[0], badge=self.t("View files  →", "Ver archivos  →"))
                t.clicked.connect(lambda checked=False, r=repo: self.open_repo(r))
                self.tiles.append(t)
        else:
            items = self.remote or list(models.catalog(self.quant.currentText(), self.catalog_path))
            # Perfil verificado con una lectura real desde OpenCode en una T4.
            if not self.remote and "T4" in self.info["gpu_name"].split() and self.quant.currentText() == "Q4_K_M":
                items.sort(key=lambda m: m.repo != "unsloth/Qwen3-8B-GGUF")
            category = self.category.currentData() or "Todos"
            first = None
            for m in items:
                if not self.remote and category not in ("Todos", m.category) and not (
                        category == "Visión" and (m.projection or m.vision)):
                    continue
                chosen_backend = self.backend.currentData() or "auto"
                if chosen_backend != "auto" and m.backend != chosen_backend:
                    continue
                requested = 0 if not self.context.currentIndex() else int(self.context.currentText())
                ctx = m.context(self.available(), self.vision.isChecked(), requested)
                state, reason = m.compatibility(
                    self.info.get("gpu_name", ""), self.available(),
                    self.info.get("compute_capability"), ctx or 4096)
                if not m.backend:
                    state, reason = "incompatible", "unknown-architecture"
                if state == "incompatible":
                    ctx = 0
                if not ctx and self.fits_only.isChecked():
                    continue
                if state == "incompatible" and reason in ("gpu-architecture", "gpu-unverified",
                                                           "unknown-architecture", "backend-unavailable"):
                    badge = self.t("Incompatible with this GPU", "Incompatible con esta GPU")
                elif not ctx:
                    badge = self.t("Does not fit or exceeds context", "No cabe o supera el contexto")
                else:
                    badge = (f"{ctx:,} tokens" +
                             (self.t("   ·   Vision", "   ·   Visión")
                              if (m.projection or m.vision) and self.vision.isChecked() else "") +
                             (self.t("   ·   Limited", "   ·   Limitado") if state == "limited" else ""))
                if ctx and first is None and not self.remote:
                    first = (len(self.tiles), m, ctx)
                    badge = self.t("Suggested   ·   ", "Sugerido   ·   ") + badge
                t = Tile(m.name, f"{m.size:.2f} GiB   ·   {self.category_label(m.category)}"
                                 f"   ·   {m.format_label}   ·   {m.backend_label}", badge=badge)
                t.setEnabled(bool(ctx))
                t.info_button = button(self.t("Model details", "Ficha del modelo"),
                                       lambda model=m, context=ctx: self.model_details(model, context))
                t.info_button.setAccessibleName(t.info_button.text() + " · " + m.name)
                t.info_button.setToolTip(m.repo + "\n" + m.file)
                t.clicked.connect(lambda checked=False, n=len(self.tiles), model=m, c=ctx: self.choose(n, model, c))
                self.tiles.append(t)
            if first:
                self.choose(*first)
            if not any(tile.isEnabled() for tile in self.tiles):
                self.hint.setText(self.t(
                    "No model fits. Try Auto context, a smaller model or another category.",
                    "Ningún modelo cabe. Prueba Auto, uno menor u otra categoría."))
        self.reflow()

    def model_details(self, model, ctx):
        dialog = QDialog(self)
        dialog.setWindowTitle(self.t("Model details", "Ficha del modelo"))
        dialog.resize(min(560, self.width() - 40), 480)
        layout = QVBoxLayout(dialog)
        view = QTextBrowser()
        view.setObjectName("guideBody")
        vision = bool(model.projection and self.vision.isChecked())
        fields = [
            ("Hugging Face", model.repo),
            (self.t("File", "Archivo"), model.file),
            (self.t("Weights", "Pesos"), f"{model.size:.2f} GiB"),
            (self.t("Profile context limit", "Límite de contexto del perfil"), f"{model.limit:,} tokens"),
            (self.t("Available VRAM", "VRAM disponible"), f"{self.available():.1f} GiB"),
            (self.t("Estimated VRAM", "VRAM estimada"),
             f"{model.memory(ctx, vision):.1f} GiB · {ctx:,} tokens" if ctx else
             self.t("Does not fit or exceeds context", "No cabe o supera el contexto")),
        ]
        fields += [
            (self.t("Format", "Formato"), model.format_label),
            (self.t("Engine", "Motor"), model.backend_label or
             self.t("No compatible engine known", "Sin motor compatible conocido")),
        ]
        if model.params_total_b:
            fields.append((self.t("Parameters", "Parámetros"),
                           f"{model.params_total_b:g}B " + self.t("total", "totales") +
                           (f" · {model.params_active_b:g}B " + self.t("active", "activos")
                            if model.params_active_b else "")))
        if model.quant_label:
            fields.append((self.t("Quantization", "Cuantización"), model.quant_label))
        if model.download_gib:
            fields.append((self.t("Download to the VM", "Descarga a la VM"),
                           f"{model.download_gib:.2f} GiB"))
        if model.gpu_requirement:
            fields.append((self.t("GPU requirement", "GPU necesaria"), model.gpu_requirement))
        state, reason = model.compatibility(
            self.info.get("gpu_name", ""), self.available(),
            self.info.get("compute_capability"), ctx or 4096)
        compat = {"compatible": self.t("Compatible", "Compatible"),
                  "limited": self.t("Compatible with limitations", "Compatible con limitaciones"),
                  "incompatible": self.t("Incompatible with this GPU", "Incompatible con esta GPU")}[state]
        fields.append((self.t("Compatibility", "Compatibilidad"),
                       compat + (f" ({reason})" if reason else "")))
        if model.files:
            fields.append((self.t("Files", "Archivos"), ", ".join(model.files)))
        if model.note:
            fields.append((self.t("Note", "Nota"), model.note))
        if model.projection:
            fields.append((self.t("Vision", "Visión"), model.projection))
        if not model.quant and model.format == "gguf":
            fields.append((self.t("External profile", "Perfil externo"),
                           self.t("Estimated limits. Check compatibility and license.",
                                  "Límites estimados. Revisa la compatibilidad y la licencia.")))
        view.setHtml(f"<h2>{html.escape(model.name)}</h2>" + "".join(
            f"<p><b>{key}</b><br>{html.escape(value)}</p>" for key, value in fields))
        layout.addWidget(view)
        layout.addLayout(row(button("Hugging Face ↗", lambda: QDesktopServices.openUrl(
            QUrl("https://huggingface.co/" + model.repo))),
            button(self.t("Close", "Cerrar"), dialog.accept, "primary")))
        dialog.exec()

    def open_repo(self, repo):
        self.query.setText(repo)
        self.lookup()

    def choose(self, i, m, ctx):
        self.selected = m, ctx
        for n, t in enumerate(self.tiles):
            t.setChecked(n == i)
        self.hint.setText(f"{m.name}   ·   {m.format_label}   ·   {m.backend_label}   ·   "
                          f"{m.memory(ctx, self.vision.isChecked()):.1f} GiB " +
                          self.t("estimated with context", "estimados con contexto"))
        self.action.setEnabled(not self.job)

    def reflow(self):
        cols = 3 if self.width() >= 940 else 2
        self.art.setVisible(self.width() >= 760)
        if hasattr(self, "body") and isinstance(self.body.layout(), QVBoxLayout):
            compact = self.width() < 800
            margin = 16 if compact else 36
            self.body.layout().setContentsMargins(margin, 12, margin, 12)
            self.steps.setSpacing(1 if self.width() < 700 else 10)
            if self.page == 0:
                direction = QHBoxLayout.Direction
                self.gpu_cells.setDirection(direction.TopToBottom if compact else direction.LeftToRight)
        for i, t in enumerate(self.tiles):
            line = i // cols
            if hasattr(t, "info_button"):
                line *= 2
                self.grid.addWidget(t.info_button, line + 1, i % cols)
            self.grid.addWidget(t, line, i % cols)
        for i in range(3):
            self.grid.setColumnStretch(i, int(i < cols))
        self.balance.setVisible(self.width() > 880 and bool(self.balance.text()))
        if hasattr(self, "back"):
            self.back.setText(self.t("←  GPUs", "←  Gráficas") if self.width() > 720 else "←")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "grid"):
            self.reflow()

    def connected(self):
        st = cli.load_state()
        self._log_secrets = [st["api_key"]] if st.get("api_key") else []
        self.subtitle.setText(st.get("display_name", self.selected[0].name if self.selected else "Colab Bridge"))
        card, l = panel()
        top = QHBoxLayout()
        self.server_label = label(self.t("Server connected", "Servidor conectado"), "section")
        top.addWidget(self.server_label)
        top.addStretch()
        l.addLayout(top)
        l.addWidget(label(st.get("tunnel_url", ""), "small", True))
        self.usage = label(self.info["gpu_name"] if self.info else self.t("GPU", "GPU"), "section", True)
        l.addWidget(self.usage)
        self.gauge = QProgressBar()
        self.gauge.setRange(0, 100)
        self.gauge.setTextVisible(False)
        l.addWidget(self.gauge)
        self.elapsed = label("")
        l.addWidget(self.elapsed)
        chat_status = self.t("Chat verified", "Chat verificado") if st.get("chat_ok") else self.t("Chat not checked yet", "Chat por comprobar")
        tools_status = self.t("verified", "verificadas") if "TOOLS=ok" in self.buffer else self.t("not confirmed", "sin confirmar")
        l.addWidget(label(f"{self.t('Context', 'Contexto')}  {st.get('context', '—')} tokens     ·     {chat_status}     ·     " +
                          self.t("Tools ", "Herramientas ") + tools_status, "small", True))
        if self.api_only:
            self.action.setText(self.t("Copy API URL", "Copiar URL de la API"))
        else:
            ok_text = (self.t("OpenCode recognises the model.", "OpenCode reconoce el modelo.")
                       if any(m in self.buffer for m in ("OpenCode reconoce", "OpenCode recognizes"))
                       else self.t("Saved; OpenCode has not confirmed it yet.",
                                   "Guardado; OpenCode aún no lo confirma."))
            l.addWidget(label(ok_text, "small", True))
        self.connection = st
        l.addWidget(label(self.t("Model  ", "Modelo  ") + st.get("resolved_model_id", st.get("alias", "")), "small", True))
        l.addLayout(row(button(self.t("Copy URL", "Copiar URL"), lambda: self.copy_field("tunnel_url")),
                        button(self.t("Copy model", "Copiar modelo"), lambda: self.copy_field("resolved_model_id")),
                        button(self.t("Copy key", "Copiar clave"), lambda: self.copy_field("api_key")), None))
        l.addLayout(row(button(self.t("Change model", "Cambiar modelo"), lambda: self.show_page(1)),
                        button(self.t("Refresh data", "Actualizar datos"), self.poll), None))
        self.box.addWidget(card)
        self.hardware = label(self.t("Checking GPU usage…", "Consultando uso de GPU…"), "small", True)
        l.addWidget(self.hardware)
        self.cost = label(self.t("Usage pending", "Consumo pendiente"), "small", True)
        l.addWidget(self.cost)
        self.box.addWidget(label(bridge.client_text(self.client, self.lang), "small", True))
        extra_buttons = [button(self.t("Test chat", "Probar chat"), self.chat),
                         button(self.t("Restore SSH", "Recuperar SSH"), lambda: self.run(["reconnect"]))]
        if not self.api_only and self.client == "OpenCode":
            extra_buttons.append(button(self.t("Copy test command", "Copiar comando de prueba"), self.copy_test))
        self.box.addLayout(row(*extra_buttons, None))
        self.hint.setText(self.t("T3 Code: Settings → Providers → refresh OpenCode → pick Colab.",
                                 "T3 Code: Settings → Providers → actualiza OpenCode → elige Colab."))
        if self.api_only:
            self.hint.setText(self.t("Paste URL, model and key into your client. OpenCode is untouched.",
                                     "Pega URL, modelo y clave en tu cliente. OpenCode no cambia."))
        elif self.client == "OpenCode":
            self.action.setText(self.t("Open OpenCode", "Abrir OpenCode"))
            self.hint.setText(self.t("Open your project, run opencode and pick Colab via /models.",
                                     "Abre tu proyecto, ejecuta opencode y elige Colab con /models."))
        self.poll()

    def copy_field(self, field):
        value = self.connection.get(field)
        if not value:
            return self.error(self.t("Connection data not available.", "Dato de conexión no disponible."))
        clipboard = QApplication.clipboard()
        clipboard.setText(value)
        self.hint.setText(self.t("Copied to the clipboard.", "Copiado al portapapeles."))
        if field == "api_key":
            self.hint.setText(self.t("Key copied for 45 s. It may remain in the clipboard history.",
                                     "Clave copiada durante 45 s. Puede permanecer en el historial del portapapeles."))
            def clear_key():
                if clipboard.text() == value:
                    clipboard.clear()
            QTimer.singleShot(45000, clear_key)

    def poll(self):
        try:
            if self.polling or self.job or not cli.colab_exe().exists():
                return
        except Exception:
            self.polling = False
            return
        self.polling = True
        self.poll_serial += 1
        serial = self.poll_serial
        self.poll_started = time.monotonic()
        page, generation, session = self.page, self.poll_generation, self.session
        def read():
            data = {"generation": generation, "page": page, "poll_serial": serial}
            try:
                try:
                    exe = cli.colab_exe()
                    usage = cli.run_capture(cli.colab_command(exe, "usage"), timeout=20, env=cli.colab_env())
                    data["usage_raw"] = usage.stdout
                except (OSError, subprocess.SubprocessError, cli.ToolError, ValueError):
                    data["usage_unavailable"] = True
                if page in (1, 2):
                    status_ok = False
                    try:
                        exe = cli.colab_exe()
                        rc, out, info = cli.run_remote(cli.REMOTE_AGENT, session, {"action": "status"},
                                                       exe, timeout=45, echo=False)
                        if isinstance(info, dict):
                            data["info"] = info
                            status_ok = info.get("ok") is not False and not info.get("error")
                            if not status_ok:
                                data["status_error"] = info.get("error") or remote_status_note(rc)
                        else:
                            data["info"] = {}
                            data["status_error"] = remote_status_note(rc, out)
                    except Exception as exc:
                        data["info"] = {}
                        data["status_error"] = str(exc)
                    data["status_ok"] = status_ok
                    # La consulta de sesiones solo se hace cuando status falla,
                    # para no alargar cada poll normal.
                    if not status_ok:
                        try:
                            exe = cli.colab_exe()
                            sessions = cli.run_capture(cli.colab_command(exe, "sessions"), timeout=30,
                                                       env=cli.colab_env())
                            if sessions.returncode == 0:
                                data["session_exists"] = session in cli.parse_sessions(sessions.stdout)
                        except Exception:
                            pass
                if page == 2:
                    try:
                        st = cli.load_state()
                        data["online"] = bool(st.get("tunnel_url") and cli.check_endpoint(st["tunnel_url"], st["api_key"], st["alias"])["ok"])
                    except Exception:
                        data["online"] = False
            except Exception as exc:
                data["poll_error"] = str(exc)
            finally:
                try:
                    self.stats.emit(data)
                except Exception:
                    pass
        threading.Thread(target=read, daemon=True).start()

    def _schedule_next_poll(self, ok=True):
        if ok:
            delay = POLL_INTERVAL
        else:
            delay = min(300, POLL_INTERVAL * (2 ** min(max(self.status_failures, 1), 2)))
        self.next_poll = time.monotonic() + delay

    def metrics(self, data):
        serial = data.get("poll_serial") if isinstance(data, dict) else None
        stale_serial = serial is not None and serial != self.poll_serial
        try:
            if stale_serial:
                return
            if serial is None or serial == self.poll_serial:
                self.polling = False
            if not isinstance(data, dict):
                return
            if (data.get("generation", self.poll_generation) != self.poll_generation
                    or data.get("page", self.page) != self.page):
                self.next_poll = 0
                return
            self.usage_raw = data.get("usage_raw", "")
            self.refresh_balance()
            page = self.page
            info = data.get("info") if isinstance(data.get("info"), dict) else {}
            status_ok = data.get("status_ok")
            if page in (1, 2) and not self.job:
                if status_ok:
                    self.status_failures = 0
                    if self.has_gpu() and info:
                        self.update_vm(info)
                elif "status_ok" in data:
                    if data.get("session_exists") is False:
                        self._mark_vm_lost()
                        return
                    self.status_failures += 1
                    if self.status_failures >= STATUS_FAILURE_THRESHOLD:
                        self._mark_vm_lost()
                        return
                elif self.has_gpu() and info:
                    self.update_vm(info)
            if page != 2 or self.job:
                self._schedule_next_poll(ok=bool(status_ok) if "status_ok" in data else True)
                return
            usage = bridge.usage(self.usage_raw, self.lang)
            if usage:
                self.cost.setText(usage + " · " + self.t("account estimate", "estimación de la cuenta"))
            else:
                self.cost.setText(self.t("Usage unavailable", "Consumo no disponible"))
            if "online" in data:
                self.subtitle.setText((self.selected[0].name if self.selected else "Colab Bridge") if data["online"]
                                      else self.t("No response from the server. Check the status.", "Sin respuesta del servidor. Comprueba el estado."))
                self.server_label.setText(self.t("Server connected", "Servidor conectado") if data["online"]
                                          else self.t("Connection not confirmed", "Conexión sin confirmar"))
                if data["online"]:
                    self.offline_streak = 0
                else:
                    self.offline_streak += 1
            if (data.get("online") is False and status_ok is not False and info.get("server_running")
                    and self.prefs.value("reconnect", True, type=bool)
                    and self.offline_streak >= OFFLINE_RECONNECT_THRESHOLD
                    and time.monotonic() > self.retry_at):
                self.retry_at = time.monotonic() + 90
                self.offline_streak = 0
                self.run(["reconnect"])
            if status_ok is not False:
                if info.get("temperature") is not None:
                    self.hardware.setText(f"{self.t('Temperature', 'Temperatura')}  {info['temperature']} °C     ·     GPU  {info['utilization']} %")
                if info.get("vram_gib") and info.get("free_gib") is not None:
                    self.info = info
                    total = info["vram_gib"]
                    used = total - info["free_gib"]
                    self.usage.setText(f"{info['gpu_name']}   ·   {used:.1f} {self.t('of', 'de')} {total:.1f} GiB {self.t('in use', 'en uso')}")
                    self.gauge.setValue(round(100 * used / total))
            self._schedule_next_poll(ok=bool(status_ok) if "status_ok" in data else True)
        finally:
            if not stale_serial and (serial is None or serial == self.poll_serial):
                self.polling = False

    def set_speed(self, number, kind):
        self.speed_num, self.speed_kind = str(number), kind
        self.speed = self.speed_text()

    def speed_text(self):
        if not self.speed_num:
            return self.t("Speed not available", "Velocidad no disponible")
        suffix = self.t("in the test", "en la prueba") if self.speed_kind == "test" else self.t("in chat", "en el chat")
        return f"{self.speed_num} tokens/s {suffix}"

    def tick(self):
        now = time.monotonic()
        if self.task_started:
            for kind, started in list(self.task_started.items()):
                # Solo caducan tareas cuyo hilo ya termino pero cuyo resultado
                # se perdio; una tarea aun viva no se borra ni permite duplicados.
                if self.task_finished.get(kind) and now - started >= TASK_DEADLINE:
                    self.tasks.discard(kind)
                    self.task_started.pop(kind, None)
                    self.task_finished.pop(kind, None)
        if self.polling and self.poll_started and now - self.poll_started >= POLL_DEADLINE:
            # Un poll colgado no debe desactivar los siguientes para siempre.
            # La generacion invalida el resultado viejo sin pisar el flag de uno nuevo.
            self.polling = False
            self.poll_serial += 1
            self.poll_started = 0.0
            self.next_poll = now + 5
        if self.job:
            stage = getattr(self, "stage", "") or self.t("Working", "Trabajando")
            since = getattr(self, "since", now)
            remaining = getattr(self, "retry_deadline", 0) - now
            if remaining > 0:
                stage += f"  {int(remaining + .999)} s"
            elif getattr(self, "retry_deadline", 0):
                stage = self.t("Checking availability", "Comprobando disponibilidad")
            elapsed = max(0, int(now - since))
            self.hint.setText(stage)
            self.job_time.setText(f"{elapsed // 60:02}:{elapsed % 60:02}")
        elif self.page == 2 and hasattr(self, "elapsed"):
            secs = int(now - (self.started or now))
            text = f"{self.t('Elapsed', 'Tiempo')}   {secs // 3600:02}:{secs // 60 % 60:02}:{secs % 60:02}    ·    {self.speed_text()}"
            if secs >= SESSION_WARNING_SECONDS:
                text += "    ·    " + self.t("Near Colab session limit", "Cerca del límite de sesión de Colab")
            self.elapsed.setText(text)
        if self.page in (1, 2) and now >= self.next_poll:
            self.poll()
        if now >= self.next_catalog_check:
            self.next_catalog_check = now + CATALOG_HEALTH_INTERVAL
            self.check_catalog_health()

    # ------------------------------------------------------------------ acciones
    def set_reserved(self, value):
        self.pending = bool(value)
        self.prefs.setValue("reserved", self.pending)
        self.prefs.sync()
        self.controls()

    def has_gpu(self):
        return bool(self.pending or self.info)

    def next(self):
        if self.page == 0:
            if not cli._ssh_exe() or not cli._ssh_keygen():
                self.error(self.t("Enable OpenSSH Client in the optional Windows features before reserving.",
                                  "Activa Cliente OpenSSH en las características opcionales de Windows antes de reservar."))
                return
            self.last_wait, self.last_ram = self.wait.currentText(), self.ram.isChecked()
            self.install_auto = self.automatic.isChecked()
            self.choose_client(self.destination.currentText())
            self.use_drive = self.drive.isChecked()
            if self.use_drive and QMessageBox.question(self, self.t("Authorize Google Drive", "Autorizar Google Drive"),
                    self.t("The VM will have access to your Drive. Models will take up space in MyDrive/ColabBridge. Continue?",
                           "La VM tendrá acceso a tu Drive. Los modelos ocuparán espacio en MyDrive/ColabBridge. ¿Continuar?")) != QMessageBox.Yes:
                return
            self.prefs.setValue("client", self.client)
            self.prefs.setValue("gpu", GPU_OPTIONS[self.gpu][3])
            self.prefs.setValue("wait", self.last_wait)
            self.prefs.setValue("ram", self.last_ram)
            self.set_reserved(True)
            self.run(["reserve", "--gpu", GPU_OPTIONS[self.gpu][3], "--max-wait", self.last_wait,
                      *(["--high-mem"] if self.last_ram else [])])
        elif self.page == 1 and self.selected:
            m, ctx = self.selected
            args = m.args(ctx, self.vision.isChecked())
            args.extend(["--secure", "--client", self.client])
            if getattr(self, "use_drive", False):
                args.append("--drive")
            if self.api_only:
                args.append("--no-configure")
            self.run(args)
        elif self.page == 2:
            if self.client == "OpenCode":
                self.open_opencode()
            elif self.api_only:
                self.copy_field("tunnel_url")
            else:
                self.open_t3()

    def copy_test(self):
        QApplication.clipboard().setText('opencode run -m colab/' + self.connection["alias"] + ' "Calculate 17 times 3"')
        self.hint.setText(self.t("Command copied.", "Comando copiado."))

    def open_opencode(self):
        exe = shutil.which("opencode")
        if not exe:
            return self.error(self.t("Install OpenCode and restart Colab Bridge so it can be detected.",
                                     "Instala OpenCode y reinicia Colab Bridge para detectarlo."))
        directory = QFileDialog.getExistingDirectory(self, self.t("Project for OpenCode", "Proyecto para OpenCode"))
        if not directory:
            return
        try:
            if os.name == "nt":
                subprocess.Popen([exe], cwd=directory, creationflags=subprocess.CREATE_NEW_CONSOLE)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-a", "Terminal", directory])
                self.hint.setText(self.t("In Terminal run opencode and select the model with /models.",
                                         "En Terminal ejecuta opencode y selecciona el modelo con /models."))
            else:
                terminal = shutil.which("x-terminal-emulator") or shutil.which("xterm")
                if not terminal:
                    return self.error(self.t("Open a terminal in your project and run opencode.",
                                             "Abre una terminal en tu proyecto y ejecuta opencode."))
                subprocess.Popen([terminal, "-e", exe], cwd=directory)
        except OSError as exc:
            self.error(str(exc))

    def open_t3(self):
        if os.name != "nt":
            if sys.platform == "darwin":
                subprocess.Popen(["open", "-a", "T3 Code"])
            elif shutil.which("t3code"):
                subprocess.Popen(["t3code"])
            else:
                self.error(self.t("Open T3 Code from the applications menu.", "Abre T3 Code desde el menú de aplicaciones."))
            return
        folder = Path(os.getenv("LOCALAPPDATA", ".")) / "Programs" / "t3code"
        exe = next(folder.glob("T3 Code*.exe"), None) or shutil.which("t3code")
        if not exe:
            exe, _ = QFileDialog.getOpenFileName(self, self.t("Select T3 Code", "Selecciona T3 Code"), "", "T3 Code (*.exe)")
        if exe:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(exe)))

    def back_to_gpu(self):
        if QMessageBox.question(self, self.t("Go back", "Volver"),
                self.t("The session stays active if it exists. To request another GPU, release the current one first. Go back to the selection?",
                       "La sesión seguirá activa si existe. Para pedir otra GPU, primero libera la actual. ¿Volver a la selección?")) == QMessageBox.Yes:
            self.show_page(0)

    def controls(self):
        busy = bool(self.job)
        searching = busy and self.page == 0
        self.back.setVisible(self.page != 0)
        self.back.setEnabled(not busy)
        # Mientras se busca GPU la pagina sigue activa: la tarjeta elegida conserva su resaltado.
        self.body.setEnabled(not busy or self.page == 0)
        if getattr(self, "opt_panel", None) is not None:
            self.opt_panel.setEnabled(not busy)
        if self.page == 0:
            for tile in self.tiles:
                tile.setAttribute(Qt.WA_TransparentForMouseEvents, searching)
        if hasattr(self, "mark_searching_tiles"):
            self.mark_searching_tiles()
        self.login.setEnabled(not busy)
        self.vm.setVisible(self.has_gpu())
        self.vm_refresh.setEnabled(not busy and self.page in (1, 2))
        self.release.setEnabled(not busy and self.has_gpu())
        self.release.setToolTip(self.t("Stop the Colab VM and release the GPU", "Detener la VM de Colab y liberar la GPU")
                                if self.has_gpu() else self.t("No GPU in use", "No hay ninguna GPU en uso"))
        can_restart = (getattr(self, "pending_restart", None) is not None
                       and not self._restart_blocked())
        self.restart_update.setVisible(can_restart)
        self.restart_update.setEnabled(can_restart)
        # Opciones sigue disponible durante la busqueda; las acciones incompatibles se desactivan dentro.
        self.options.setEnabled(True)
        self.sync_menu_state()
        self.action.setVisible(not busy)
        self.action.setEnabled(self.page != 1 or bool(self.selected))
        self.cancel.setVisible(busy)
        self.cancel.setEnabled(busy)
        self.progress.setVisible(busy)
        self.job_time.setVisible(busy)
        height = self.cancel.sizeHint().height() if busy else 0
        self.job_time.setMinimumHeight(height)
        self.hint.setMinimumHeight(height)
        self.hint.set_busy(busy)

    def run(self, args):
        if self.job:
            return
        self.poll_generation += 1
        self.poll_serial += 1
        self.polling = False
        self.poll_started = 0.0
        self.job = args[0]
        if self.job in ("reserve", "up", "down"):
            self.recovery_superseded = True
        if self.job in ("reserve", "up"):
            args = [*args, "--session", self.session]
        self.stage = {
            "reserve": self.t("Searching for a GPU on Colab", "Buscando GPU en Colab"),
            "up": self.t("Preparing the machine", "Preparando la máquina"),
            "down": self.t("Releasing the GPU", "Liberando GPU"),
            "login": self.t("Connecting to Google", "Conectando con Google"),
        }.get(self.job, self.t("Contacting the service", "Consultando el servicio"))
        self.retry_deadline = 0
        self.progress_line = ""
        self.since = time.monotonic()
        self.buffer = ""
        self.cancelled = False
        self.searching_gpu = None
        if self.page == 0:
            self.mark_searching_tiles()
        self.progress.setRange(0, 0)
        self.alert.hide()
        self.controls()
        self.tick()
        def worker():
            code = 1
            try:
                process_env = cli.colab_env()
                process_env["COLAB_T3_LANG"] = self.lang
                self.proc = subprocess.Popen([str(PY), "-u", str(ROOT / "colab_t3.py"), *args],
                    cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    env=process_env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    start_new_session=os.name != "nt")
                with self.proc as proc:
                    decoder = codecs.getincrementaldecoder("utf-8")("replace")
                    while chunk := proc.stdout.read1(8192):
                        self.output.emit(decoder.decode(chunk))
                    code = proc.wait()
            except Exception as exc:
                self.output.emit(str(exc))
            self.finished.emit(code)
        threading.Thread(target=worker, daemon=True).start()

    def consume(self, text):
        text = cli.ANSI_RE.sub("", text)
        self.buffer += text
        if len(self.buffer) > 65536:
            # Keep protocol results even if progress output fills the parsing window.
            head, tail = self.buffer[:-32768], self.buffer[-32768:]
            split = tail.find("\n")
            if split >= 0:
                head += tail[:split]
                tail = tail[split+1:]
            markers = ("TOOLS=ok", "OpenCode reconoce", "OpenCode recognizes",
                       "Iniciando llama-server", "Starting llama-server")
            saved = [m for m in markers if m in head]
            for pattern in (r"GPU_INFO=[^\n]+", r"SPEED=[\d.]+"):
                matches = re.findall(pattern, head)
                if matches:
                    saved.append(matches[-1][:8192])
            self.buffer = "\n".join([*saved, tail])
        self.append_log(text)
        prompt = "Press Enter after you have granted access"
        if prompt in self.buffer:
            self.buffer = self.buffer.replace(prompt, "")
            links = re.findall(r"https://[\w.-]+\.google\.com/\S+", self.buffer)
            if links:
                self.url = links[-1]
                self.authbar.show()
                self.auth.setEnabled(False)
                self.auth.setPlaceholderText(self.t("After authorizing Drive, click Send", "Tras autorizar Drive, pulsa Enviar"))
                self.stage = self.t("Authorize Drive in the browser and click Send", "Autoriza Drive en el navegador y pulsa Enviar")
            else:
                self.google_link.hide()
                self.error(self.t("Open the Drive link in View activity and click Send after authorizing.",
                                  "Abre el enlace de Drive en Ver actividad y pulsa Enviar tras autorizar."))
                self.authbar.show()
                self.auth.setEnabled(False)
        if "Enter the authorization code:" in self.buffer:
            matches = re.findall(r"https://accounts\.google\.com/\S+", self.buffer)
            if matches and self.authbar.isHidden():
                self.url = matches[-1]
                self.authbar.show()
                self.auth.setFocus()
                self.stage = self.t("Authorize your account in Google and paste the code", "Autoriza tu cuenta en Google y pega el código")
                self.buffer = self.buffer.replace("Enter the authorization code:", "")
        stages = [
            (("Solicitando ", "Requesting "), "Requesting GPU", "Solicitando GPU"),
            (("sin capacidad", "no capacity"), "Waiting for availability", "Esperando disponibilidad"),
            (("Preparando la VM", "Preparing the Colab VM"), "Preparing llama.cpp for CUDA", "Preparando llama.cpp para CUDA"),
            ((" :: ",), "Downloading weights", "Descargando pesos"),
            (("Iniciando llama-server", "Starting llama-server"), "Loading the model into the GPU", "Cargando el modelo en la GPU"),
            (("Iniciando vLLM", "Starting vLLM"), "Loading the model into the GPU", "Cargando el modelo en la GPU"),
            (("Instalando el fork oficial de vLLM", "Installing the Mistral vLLM fork"), "Installing the Mistral vLLM fork", "Instalando el fork de vLLM de Mistral"),
            (("Instalando vLLM en la VM", "Installing vLLM on the VM"), "Installing vLLM on the VM", "Instalando vLLM en la VM"),
            (("no es compatible con NemoChonk", "Incompatible GPU for this model"), "Incompatible GPU for this model", "GPU incompatible con este modelo"),
            (("Abriendo tunel", "Opening local SSH tunnel", "Opening a Cloudflare tunnel"), "Opening the SSH tunnel", "Abriendo el túnel SSH"),
            (("Probando una peticion", "Testing a minimal chat request"), "Testing chat", "Probando el chat"),
            (("Validando herramientas", "Validating tools"), "Validating tools", "Validando herramientas"),
            (("Configuracion de OpenCode", "OpenCode configuration updated"), "Configuring OpenCode", "Configurando OpenCode"),
        ]
        lines = (getattr(self, "progress_line", "") + text).replace("\r", "\n").split("\n")
        self.progress_line = lines.pop()[-2048:]
        for line in lines:
            for markers, en, es in stages:
                if any(marker in line for marker in markers):
                    self.retry_deadline = 0
                    self.stage = self.t(en, es)
                    self.progress.setRange(0, 0)
                    gpu = re.search(r"(?:Solicitando|Requesting) ([A-Z0-9]+)[. ]", line)
                    if gpu:
                        self.stage += "  ·  " + gpu[1]
                        if self.job == "reserve":
                            self.set_searching_gpu(gpu[1])
                    elif any(m in line for m in ("sin capacidad", "no capacity")) and self.job == "reserve":
                        self.set_searching_gpu(None)
            retry = re.search(r"GPU_(RETRY|TIMEOUT)=(\d+(?:\.\d+)?)", line)
            if retry:
                self.retry_deadline = time.monotonic() + float(retry[2])
                self.stage = (self.t("No capacity · Retrying in", "Sin capacidad · Nuevo intento en")
                              if retry[1] == "RETRY" else self.t("Search ends in", "La búsqueda termina en"))
                if self.job == "reserve":
                    self.set_searching_gpu(None)
            transfer = re.search(r"TRANSFER_GIB=(\d+(?:\.\d+)?)", line)
            if transfer and self.selected and not any(
                    m in self.buffer for m in ("Iniciando llama-server", "Starting llama-server",
                                               "Iniciando vLLM", "Starting vLLM")):
                download = getattr(self.selected[0], "download_gib", 0)
                size = download if isinstance(download, (int, float)) and download else self.selected[0].size
                value = float(transfer[1])
                self.stage = self.t("Downloading model", "Descargando modelo") + f"   ·   {value:.2f} GiB"
                if size and value > 0:
                    percent = min(99, int(100 * value / size))
                    self.stage += f" / ~{size:.1f} GiB   ·   ≈{percent}%"
                    self.progress.setRange(0, 100)
                    self.progress.setValue(percent)
        self.tick()

    def send(self):
        if self.proc and (self.auth.text().strip() or not self.auth.isEnabled()):
            try:
                self.proc.stdin.write((self.auth.text().strip() + "\n").encode())
                self.proc.stdin.flush()
                self.stage = self.t("Validating authorization", "Validando autorización")
            except OSError:
                self.error(self.t("Google did not receive the code. Try Connect again.", "Google no recibió el código. Vuelve a conectar."))
            self.auth.clear()
            self.auth.setEnabled(True)
            self.auth.setPlaceholderText(self.t("Paste the Google code", "Pega el código de Google"))
            self.authbar.hide()

    def error(self, text):
        self.alert.setText(text[:360])
        self.alert.show()

    def done(self, code):
        job, self.job, self.proc = self.job, None, None
        self.searching_gpu = None
        if hasattr(self, "mark_searching_tiles"):
            self.mark_searching_tiles()
        if self.log_pending or self.discard_log_line:
            self.append_log("\n")
        self.google_link.show()
        self.auth.setEnabled(True)
        self.auth.setPlaceholderText(self.t("Paste the Google code", "Pega el código de Google"))
        self.auth.clear()
        self.authbar.hide()
        if code or self.cancelled:
            self.exit_after_down = False
            detail = self.mask_log(self.buffer.split("ERROR: ")[-1],
                                   getattr(self, "_log_secrets", [])).strip().splitlines()
            msg = (self.t("Operation cancelled.", "Operación cancelada.") if self.cancelled
                   else (detail[0][:190] if detail else self.t("Operation failed.", "Operación fallida.")))
            if job in ("reserve", "up"):
                self.set_reserved(False)
                if not self.cancelled or job == "up":
                    msg += " " + self.t("The GPU might still be active.", "La GPU podría seguir activa.")
                self.error(msg)
                self._probe_reason, self._probe_job = "after_failure", job
                self.probe()
            elif job == "down":
                msg += " " + self.t("The GPU might still be active. Check Status or click Release GPU.",
                                    "La GPU podría seguir activa. Comprueba Estado o pulsa Liberar GPU.")
                self.error(msg)
            else:
                self.error(msg)
            self.controls()
            return
        self.controls()
        self.hint.setText(self.t("Check the activity to see the details.", "Consulta la actividad para ver los detalles."))
        if job == "reserve":
            rows = re.findall(r"GPU_INFO=(.+)", self.buffer)
            if not rows:
                self.error(self.t("Could not read the GPU. Check the session or release it.",
                                  "No se pudo leer la GPU. Comprueba la sesión o libérala."))
                return
            self.info = json.loads(rows[-1])
            self.sync_gpu_from_info(self.info)
            self.update_vm(self.info)
            st = cli.load_state()
            ts = st.get("session_started_at") if isinstance(st, dict) and st.get("session") == self.session else None
            if not ts:
                ts = self.session_started_at
            if not ts and self.info.get("uptime_seconds") is not None:
                try:
                    ts = time.time() - max(0.0, float(self.info["uptime_seconds"]))
                except (TypeError, ValueError):
                    ts = None
            if ts:
                self.session_started_at = ts
                try:
                    age = max(0.0, time.time() - float(ts))
                except (TypeError, ValueError):
                    age = 0.0
                self.started = time.monotonic() - age
            else:
                self.started = time.monotonic()
                self.session_started_at = time.time()
            self.status_failures = 0
            self.offline_streak = 0
            self.show_page(1)
            self.notify_gpu_found(self.info)
            if self.install_auto and self.selected:
                self.next()
            else:
                self.poll()
        elif job == "up":
            self.transcript = []
            speed = re.findall(r"SPEED=([\d.]+)", self.buffer)
            self.set_speed(speed[-1] if speed else "", "test")
            st = cli.load_state()
            self.session_started_at = st.get("session_started_at")
            if self.started is None:
                age = 0.0
                if self.session_started_at:
                    try:
                        age = max(0.0, time.time() - float(self.session_started_at))
                    except (TypeError, ValueError):
                        age = 0.0
                self.started = time.monotonic() - age
            self.status_failures = 0
            self.offline_streak = 0
            self.show_page(2)
        elif job == "down":
            self.info = None
            self.session_started_at = None
            self.started = None
            self.status_failures = 0
            self.offline_streak = 0
            self.set_reserved(False)
            self.connection = {}
            self.transcript = []
            if self.exit_after_down:
                self.close()
                return
            self.usage_raw = ""
            self.refresh_balance()
            self.show_page(0)
            self.poll()
            self.hint.setText(self.t("Session stopped on Colab.", "Sesión detenida en Colab."))
        elif job == "reconnect":
            self.offline_streak = 0
            self.status_failures = 0
            self.hint.setText(self.t("Tunnel restored.", "Túnel recuperado."))
            self.poll()
        elif job == "login":
            self.google_connected = True
            self.login.setText(self.t("Google connected", "Google conectado"))
            self.hint.setText(self.t("Account linked. You can now search for a GPU.", "Cuenta vinculada. Ya puedes buscar una GPU."))
            self.poll()
        else:
            self.hint.setText(self.t("Operation completed. Check the activity.", "Operación completada. Consulta la actividad."))
        self.controls()

    def down(self):
        if not self.has_gpu():
            return
        if QMessageBox.question(self, self.t("Release GPU", "Liberar GPU"),
                self.t(f"Stop the session '{self.session}' on Colab? Temporary files on the VM will be lost.",
                       f"¿Detener la sesión '{self.session}' en Colab? Se perderán los archivos temporales de la VM.",
                       f"Deter a sesión '{self.session}' en Colab? Perderanse os ficheiros temporais da VM.")) == QMessageBox.Yes:
            self.run(["down", "--session", self.session])

    def stop(self):
        proc = self.proc
        if not proc or proc.poll() is not None:
            return
        if QMessageBox.question(self, self.t("Cancel", "Cancelar"),
                self.t("Stop the local operation? The VM may keep consuming units until you click Release GPU.",
                       "¿Detener la operación local? La VM puede seguir consumiendo unidades hasta que pulses Liberar GPU.")) == QMessageBox.Yes:
            # The modal dialog can dispatch completion events or start a new job.
            if self.proc is not proc or proc.poll() is not None:
                return
            self.cancelled = True
            pid = proc.pid
            if os.name == "nt":
                threading.Thread(target=lambda: cli.run_capture(["taskkill", "/PID", str(pid), "/T", "/F"]), daemon=True).start()
            else:
                import signal
                try:
                    os.killpg(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

    def closeEvent(self, event):
        if self.job:
            self.stop()
            event.ignore()
        elif self.has_gpu():
            if self.prefs.value("auto_down", False, type=bool):
                event.ignore()
                self.exit_after_down = True
                self.run(["down", "--session", self.session])
                return
            if QMessageBox.question(self, self.t("Colab session", "Sesión de Colab"),
                    self.t("Close and keep the session active? It may consume units. Choose No to go back and release it.",
                           "¿Cerrar y mantener la sesión activa? Puede consumir unidades. Elige No para volver y liberarla.")) != QMessageBox.Yes:
                event.ignore()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    cli.state_dir().mkdir(exist_ok=True, parents=True)
    lock = QLockFile(str(cli.state_dir() / "studio.lock"))
    if not lock.tryLock(0):
        QMessageBox.information(None, "Colab Bridge", "Ya hay un asistente abierto. / The assistant is already open.")
        return 0
    window = Studio()
    window.show()
    QTimer.singleShot(0, window.show_first_run_guide)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
