"""Color palettes, Qt stylesheet generation, check icon, and theme helpers for Studio."""

from functools import lru_cache
import os
from string import Template

from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF

import colab_t3 as cli

PALETTES = {
    "dark": dict(
        window="#0a1220", panel="#121e32", panel2="#0f1a2b", header="#0d1829", footer="#0f1a2b",
        border="#24395a", divider="#223655", text="#e9f1ff", muted="#9db2d4", strong="#ffffff",
        tag="#8fb4ff", pill_bg="#1a3157", pill_text="#c3d8ff", pill_hi_bg="#2f5fe6", pill_hi_text="#ffffff",
        accent="#5b8cff", on_accent="#ffffff", focus="#9ec1ff",
        input_bg="#0c1729", input_border="#2e466b", input_hover="#152744",
        btn_bg="#1b2d4a", btn_border="#36527d", btn_text="#e7efff", btn_hover="#25406a",
        primary="#2f5ad0", primary_hover="#2549b5", primary_border="#7ea1ff",
        danger_bg="#3b1a24", danger_border="#853a4d", danger_text="#ffb9b2", danger_hover="#54232f",
        stop_bg="#e03131", stop_hover="#c92a2a", stop_border="#ff6b6b", stop_text="#ffffff",
        flat="#a9c3ea", flat_hover_bg="#1a3053", flat_hover="#ffffff",
        alert_bg="#3b1d1d", alert_border="#7d3c3c", alert_text="#ffd0c8",
        disabled_bg="#182438", disabled_text="#8fa3c4", disabled_border="#2b405f",
        tile_bg="#14233c", tile_hover="#192b48", tile_border="#2a4166", tile_checked="#1b3763",
        tile_checked_border="#5b8cff", tile_title="#eef4ff", tile_detail="#a9bfe0", tile_badge="#8fb4ff",
        tile_disabled="#8fa3c4", tile_bar_on="#4d82ff", tile_bar_off="#3c5a8f", tile_bar_empty="#20314d",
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
        accent="#2f5fe6", on_accent="#ffffff", focus="#1d4ed8",
        input_bg="#ffffff", input_border="#b9c8de", input_hover="#f1f5fd",
        btn_bg="#e8effc", btn_border="#b6c8e6", btn_text="#1b3763", btn_hover="#d8e6ff",
        primary="#2f5fe6", primary_hover="#244dc4", primary_border="#2f5fe6",
        danger_bg="#fdecec", danger_border="#e3a3a3", danger_text="#a92a20", danger_hover="#f9dada",
        stop_bg="#dc2626", stop_hover="#b91c1c", stop_border="#dc2626", stop_text="#ffffff",
        flat="#2f5596", flat_hover_bg="#e1eafb", flat_hover="#1f4699",
        alert_bg="#fdece8", alert_border="#efb6aa", alert_text="#8f2b1c",
        disabled_bg="#e7ebf2", disabled_text="#5d6b80", disabled_border="#c3cedf",
        tile_bg="#f8fafe", tile_hover="#f1f5fd", tile_border="#c9d6ea", tile_checked="#e3edff",
        tile_checked_border="#2f5fe6", tile_title="#14233c", tile_detail="#516585", tile_badge="#2f5fe6",
        tile_disabled="#5d6b80", tile_bar_on="#2f5fe6", tile_bar_off="#9db8ef", tile_bar_empty="#dfe6f2",
        ring="#8a9bb5", ring_checked="#2f5fe6",
        chip=("#b1c7ff", "#7198ff", "#2f5fe6"), chip_pen="#ffffff", chip_lines="#dce8ff",
        console_bg="#0b1322", console_border="#24395a", console_text="#d5e4ff", console_title="#1e3a8a",
        bar_bg="#d7e1f2", thumb="#b3c2da", arrow="#516585",
        guide_bg="#ffffff", guide_card="#f7f9fe", guide_accent_card="#e9f0ff", guide_border="#cfdaea",
        guide_text="#14233c", guide_muted="#42567a", guide_hi="#2f5fe6", log_error="#ff9b9b",
        log_ok="#7ee2b8", log_step="#8fc1ff", log_dim="#9db2d4",
    ),
}
_DARK = True


def set_dark(dark):
    global _DARK
    _DARK = bool(dark)
    return _DARK


def is_dark():
    return _DARK


def colors():
    return PALETTES["dark" if _DARK else "light"]


@lru_cache(maxsize=1)
def _reduce_motion_registry():
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Control Panel\Desktop\WindowMetrics") as key:
                return str(winreg.QueryValueEx(key, "MinAnimate")[0]).strip() == "0"
        except OSError:
            pass
    return False


def reduce_motion_enabled():
    env = str(os.environ.get("BRIDGE_REDUCE_MOTION", "") or "").strip().casefold()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    return _reduce_motion_registry()


_QSS = Template("""
QWidget { color: $text; font: 10.5pt 'Segoe UI'; }
QWidget#window, QScrollArea, QWidget#body, QDialog { background: $window; }
QFrame#header { background: $header; border: 0; border-bottom: 1px solid $divider; }
QFrame#footer { background: $footer; border: 0; border-top: 1px solid $divider; }
QFrame#panel { background: $panel; border: 1px solid $border; border-radius: 16px; }
QFrame#console { background: $panel2; border: 1px solid $border; border-radius: 14px; }
QFrame#connector { background: $border; border: none; min-height: 1px; max-height: 1px; }
QLabel { background: transparent; }
QLabel#brand { font-size: 15pt; font-weight: 700; color: $strong; }
QLabel#title { font-size: 22.5pt; font-weight: 700; color: $strong; }
QLabel#section { font-size: 11.25pt; font-weight: 700; color: $strong; }
QLabel#jobTime { color: $pill_text; background: $pill_bg; border-radius: 10px; padding: 8px 10px; font-family: Consolas, monospace; font-size: 11.25pt; font-weight: 600; }
QLabel#small { color: $muted; font-size: 9.75pt; }
QLabel#tag { color: $tag; font-weight: 800; font-size: 9pt; letter-spacing: 1.5px; }
QLabel#pill { color: $pill_text; background: $pill_bg; border-radius: 13px; padding: 6px 14px; font-weight: 600; font-size: 9.75pt; }
QLabel#pillActive { color: $pill_hi_text; background: $pill_hi_bg; border-radius: 13px; padding: 6px 14px; font-weight: 700; font-size: 9.75pt; }
QLabel#balance { color: $pill_text; background: $pill_bg; border-radius: 12px; padding: 5px 12px; font-weight: 600; font-size: 9pt; }
QLabel#alert { color: $alert_text; background: $alert_bg; border: 1px solid $alert_border; border-radius: 10px; padding: 10px 12px; }
QLabel#alert:focus { border: 2px solid $focus; }
QLabel#consoleTitle { color: $console_title; font-size: 8.25pt; font-weight: 800; letter-spacing: 1.5px; }
QPushButton { background: $btn_bg; color: $btn_text; border: 1px solid $btn_border; border-radius: 10px; padding: 9px 16px; min-height: 20px; font-weight: 600; }
QPushButton:hover { background: $btn_hover; border-color: $accent; color: $strong; }
QPushButton:pressed { background: $input_hover; }
QPushButton:disabled { background: $disabled_bg; color: $disabled_text; border-color: $disabled_border; }
QPushButton:focus, QPushButton#primary:focus, QPushButton#stop:focus, QPushButton#danger:focus, QPushButton#flat:focus, QPushButton#menuBtn:focus, QPushButton#tile:focus { border: 2px solid $focus; }
QPushButton#primary { background: $primary; color: $on_accent; border: 1px solid $primary_border; padding: 12px 26px; font-size: 11.25pt; font-weight: 700; }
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
QPushButton#tile:checked:focus { border: 2px solid $focus; }
QPushButton#tile:disabled { background: $disabled_bg; border-color: $disabled_border; }
QComboBox, QLineEdit { background: $input_bg; color: $text; border: 1px solid $input_border; border-radius: 10px; padding: 8px 14px; min-height: 20px; selection-background-color: $primary; selection-color: $on_accent; }
QComboBox { padding-right: 36px; }
QComboBox:hover, QComboBox:focus, QComboBox:on, QLineEdit:focus { border-color: $accent; background: $input_hover; }
QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus { border: 2px solid $focus; }
QComboBox:disabled, QLineEdit:disabled { background: $disabled_bg; color: $disabled_text; border-color: $disabled_border; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: top right; width: 36px; border: none; background: transparent; }
QComboBox::down-arrow { image: none; width: 0px; height: 0px; }
QComboBox QAbstractItemView { background: $panel; color: $text; border: 1px solid $border; border-radius: 10px; padding: 4px; selection-background-color: $pill_bg; selection-color: $text; }
QComboBox QAbstractItemView::item { min-height: 30px; padding: 4px 10px; }
QPlainTextEdit, QTextEdit { background: $input_bg; color: $text; border: 1px solid $input_border; border-radius: 10px; padding: 8px; selection-background-color: $primary; selection-color: $on_accent; }
QTextEdit#log { background: $console_bg; color: $console_text; border: 1px solid $console_border; border-radius: 10px; font: 9.75pt 'Cascadia Mono', 'Consolas', monospace; padding: 10px; }
QTextBrowser#guideBody { background: $guide_bg; border: 1px solid $border; border-radius: 12px; padding: 8px; color: $guide_text; }
QMenu { background: $panel; color: $text; border: 1px solid $border; border-radius: 12px; padding: 6px; }
QMenu::item { background: transparent; color: $text; padding: 8px 26px 8px 12px; border-radius: 7px; }
QMenu::item:selected { background: $btn_hover; color: $strong; }
QMenu::item:disabled { color: $disabled_text; }
QMenu::separator { height: 1px; background: $border; margin: 6px 8px; }
QMenu::indicator { width: 16px; height: 16px; }
QProgressBar { background: $bar_bg; border: 0; border-radius: 5px; height: 10px; max-height: 10px; }
QProgressBar::chunk { background: $accent; border-radius: 5px; }
QCheckBox { spacing: 8px; color: $text; background: transparent; padding: 2px 4px; border: 1px solid transparent; border-radius: 6px; }
QCheckBox:focus { color: $strong; border: 2px solid $focus; }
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

    def valid(target):
        try:
            if not target.is_file() or target.stat().st_size <= 0:
                return False
            image = QImage(str(target))
            return not image.isNull() and image.width() > 0 and image.height() > 0
        except OSError:
            return False

    if not valid(path):
        image = QImage(28, 28, QImage.Format_ARGB32)
        image.fill(Qt.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor("#ffffff"), 3.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.drawPolyline(QPolygonF([QPointF(6, 14.5), QPointF(11.5, 20), QPointF(22, 8.5)]))
        painter.end()
        temp = folder / "check.png.tmp"
        try:
            if image.save(str(temp), "PNG"):
                os.replace(temp, path)
            else:
                image.save(str(path), "PNG")
        except OSError:
            image.save(str(path), "PNG")
        finally:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
    return path


def build_style():
    data = dict(colors())
    data["check_icon"] = check_icon_path().as_posix()
    return _QSS.substitute(data)
