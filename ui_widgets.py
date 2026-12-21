"""Reusable Qt widget subclasses and layout helpers for Studio."""

from math import cos, tau
import time

from PySide6.QtCore import Qt, QPointF, QRectF, QTimer
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

import ui_theme

WAIT_OPTIONS = ("30m", "1h", "2h", "3h", "6h", "12h")

_reduce_motion_fn = ui_theme.reduce_motion_enabled


def set_reduce_motion_fn(fn):
    """Allow studio.py (and tests patching studio.reduce_motion_enabled) to hook motion checks."""
    global _reduce_motion_fn
    _reduce_motion_fn = fn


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
    FRAME_INTERVAL_MS = 66  # ~15 fps: animacion ligera incluso en tareas largas

    def __init__(self):
        super().__init__()
        self.frames = QTimer(self)
        self.frames.setTimerType(Qt.PreciseTimer)
        self.frames.timeout.connect(self.update)

    def showEvent(self, event):
        super().showEvent(event)
        if not _reduce_motion_fn():
            self.frames.start(self.FRAME_INTERVAL_MS)
        else:
            self.frames.stop()
            self.update()

    def hideEvent(self, event):
        self.frames.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        c = ui_theme.colors()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(c["bar_bg"]))
        width, height = self.width(), self.height()
        radius = height / 2
        painter.drawRoundedRect(self.rect(), radius, radius)
        phase = 0.0 if _reduce_motion_fn() else time.monotonic() % 1.8 / 1.8
        painter.setBrush(QColor(c["accent"]))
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
        c = ui_theme.colors()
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
        super().__init__(list(WAIT_OPTIONS))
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
        self._announced = ""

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

    def setText(self, text):
        super().setText(text)
        if text:
            self.setAccessibleName(text)
            self.setAccessibleDescription(text)

    def paintEvent(self, event):
        if not self._busy:
            super().paintEvent(event)
            return
        c = ui_theme.colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(0.5, 0.5, max(1, self.width() - 1), max(1, self.height() - 1))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(c["pill_bg"]))
        p.drawRoundedRect(rect, 10, 10)
        p.setBrush(QColor(c["accent"]))
        p.drawRoundedRect(QRectF(9, 8, 4, max(8.0, rect.height() - 16)), 2, 2)
        font = p.font()
        font.setPointSizeF(11.25)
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
        c = ui_theme.colors()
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
        self.setAccessibleName(" · ".join(part for part in (title, detail, badge) if part))
        self.setAccessibleDescription(" · ".join(part for part in (title, detail, badge) if part))
        self.setToolTip(title + "\n" + detail + (("\n" + badge) if badge else ""))
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.height_ = 126 if bars else 124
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
        c = ui_theme.colors()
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
        if self.bars:
            for text, y, size, tint, bold in [(self.title, 31, 16, title_c, True),
                                               (self.detail, 59, 13, detail_c, False),
                                               (badge_text, 85, 12, badge_c, True)]:
                font = p.font()
                font.setPointSizeF(size * 0.75)
                font.setBold(bold)
                p.setFont(font)
                p.setPen(QColor(tint))
                p.drawText(18, y, p.fontMetrics().elidedText(text, Qt.ElideRight, self.width() - (58 if y == 31 else 34)))
        else:
            font = p.font()
            font.setPointSizeF(15 * 0.75)
            font.setBold(True)
            p.setFont(font)
            p.setPen(QColor(title_c))
            p.drawText(18, 30, p.fontMetrics().elidedText(self.title, Qt.ElideRight, max(20, self.width() - 58)))

            text_w = max(40, self.width() - 36)
            font.setPointSizeF(12.5 * 0.75)
            font.setBold(False)
            p.setFont(font)
            p.setPen(QColor(detail_c))
            detail_rect = QRectF(18, 42, text_w, 38)
            p.drawText(detail_rect, int(Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap), self.detail)

            if badge_text:
                font.setPointSizeF(12 * 0.75)
                font.setBold(True)
                p.setFont(font)
                p.setPen(QColor(badge_c))
                badge_rect = QRectF(18, 82, text_w, 34)
                p.drawText(badge_rect, int(Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap), badge_text)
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
