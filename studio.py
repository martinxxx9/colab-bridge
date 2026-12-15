"""Asistente de escritorio para Colab Bridge."""
import codecs
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl, Signal, QSettings, QPointF, QRectF, QLockFile
from PySide6.QtGui import QColor, QDesktopServices, QPainter, QPen, QPolygonF, QTextCursor, QIcon
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QPushButton, QFrame, QGridLayout,
    QVBoxLayout, QHBoxLayout, QComboBox, QCheckBox, QLineEdit, QPlainTextEdit, QProgressBar,
    QScrollArea, QMessageBox, QFileDialog, QSizePolicy)
import colab_t3 as cli
import models
import bridge
from PySide6.QtWidgets import QDialog, QTextBrowser, QMenu

ROOT = Path(__file__).resolve().parent
PY = Path(sys.executable).with_name("python.exe") if os.name == "nt" else Path(sys.executable)
GPUS = [("A100, H100 y G4", "40–96 GB", cli.DEFAULT_GPU), ("A100", "40 / 80 GB", "A100"),
        ("H100", "80 GB", "H100"), ("G4", "96 GB", "G4"), ("L4", "24 GB", "L4"), ("T4", "16 GB", "T4")]
STYLE = """
QWidget {color:#182742; font: 14px 'Segoe UI';}
QWidget#window,QScrollArea,QWidget#body {background:#f4f6fb;border:0}
QFrame#panel,QFrame#header {background:white;border:1px solid #dfe5ef;border-radius:16px}
QFrame#header {border-radius:0;border:0;border-bottom:1px solid #dfe5ef}
QLabel {background:transparent}
QLabel#brand {font-size:20px;font-weight:700}
QLabel#title {font-size:29px;font-weight:700}
QLabel#section {font-size:17px;font-weight:600}
QLabel#small {color:#556781;font-size:13px}
QLabel#tag {color:#2755d1;font-weight:700;font-size:12px;letter-spacing:1px}
QLabel#pill {color:#2551c2;background:#ebf1ff;border-radius:12px;padding:5px 12px;font-weight:600}
QLabel#alert {color:#933828;background:#ffede7;border-radius:10px;padding:12px}
QPushButton,QComboBox,QLineEdit {border:1px solid #d9e1ef;background:white;border-radius:9px;padding:9px 14px;min-height:20px}
QPushButton {font-weight:600}
QPushButton:hover,QComboBox:hover,QLineEdit:focus {background:#f2f6ff;border-color:#7899ff}
QPushButton#primary {background:#315ce8;color:white;border:0;padding:12px 23px;font-size:15px}
QPushButton#primary:hover {background:#244ac9}
QPushButton#danger {color:#b33737;border-color:#f0d7d7}
QPushButton#flat {border:0;background:transparent;color:#365478;padding:6px}
QPushButton#flat:hover {color:#2552d5}
QPushButton#tile {padding:0;min-height:96px;border-radius:14px;text-align:left}
QPushButton#tile:checked {border:2px solid #3863ef;background:#edf3ff}
QPushButton:disabled,QPushButton#primary:disabled {background:#e5eaf4;color:#8390a7}
QProgressBar {background:#dae4f6;border:0;border-radius:4px;height:8px;max-height:8px}
QProgressBar::chunk {background:#3863ef;border-radius:4px}
QPlainTextEdit {background:white;border:1px solid #d9e1ef;border-radius:9px;padding:8px}
QCheckBox {spacing:7px}
QComboBox#wait {min-width:42px;padding-right:30px}
QComboBox#wait:hover,QComboBox#wait:focus,QComboBox#wait:on {background:#f2f6ff;border-color:#7899ff}
QComboBox#wait::drop-down {width:32px;border:none;background:transparent}
QComboBox#wait::down-arrow {image:none;width:0;height:0}
QComboBox QAbstractItemView {background:white;selection-background-color:#dae6ff;selection-color:#16345e}
"""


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
    w = QComboBox()
    w.addItems(items)
    return w


class WaitCombo(QComboBox):
    def __init__(self):
        super().__init__()
        self.setObjectName("wait")
        self.setAccessibleName("Espera máxima")
        self.setCursor(Qt.PointingHandCursor)
        self.addItems(["30m", "1h", "2h", "3h", "6h", "12h"])

    def paintEvent(self, event):
        super().paintEvent(event)
        opened = self.view().isVisible()
        active = opened or self.underMouse() or self.hasFocus()
        color = "#315ce8" if active else "#556781"
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(color if self.isEnabled() else "#a5b2c7"), 1.8,
                      Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.translate(self.width() - 17, self.height() / 2)
        if opened:
            p.rotate(180)
        p.drawPolyline(QPolygonF([QPointF(-4.5, -2), QPointF(0, 2.5), QPointF(4.5, -2)]))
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
    layout.setContentsMargins(21, 17, 21, 17)
    layout.setSpacing(12)
    return frame, layout


class Chip(QWidget):
    """Ilustración vectorial de las capas de una GPU."""
    def __init__(self):
        super().__init__()
        self.setFixedSize(144, 96)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        for i in range(3):
            y = 63 - i * 15
            p.setPen(QPen(QColor("#ffffff"), 1.5))
            p.setBrush(QColor(["#b1c7ff", "#7198ff", "#315be5"][i]))
            p.drawPolygon(QPolygonF([QPointF(13,y), QPointF(72,y-28), QPointF(131,y), QPointF(72,y+28)]))
        p.setPen(QPen(QColor("#dce8ff"), 1.7))
        for i in range(-2,3):
            p.drawLine(51+i*6, 32+i*3, 73+i*6, 22+i*3)
            p.drawLine(71+i*6, 43+i*3, 93+i*6, 33+i*3)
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
        self.setStyleSheet("min-height:114px;max-height:114px" if bars else "min-height:95px;max-height:95px")
        self.title, self.detail, self.bars, self.badge = title, detail, bars, badge

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        color = "#305ee7" if self.isChecked() else "#8190ab"
        p.setPen(QPen(QColor(color), 1.5))
        p.drawEllipse(QPointF(self.width()-23, 23), 8, 8)
        if self.isChecked():
            p.setBrush(QColor(color))
            p.drawEllipse(QPointF(self.width()-23, 23), 4, 4)
        for text, y, size, tint in [(self.title,29,16,"#152748"),(self.detail,55,13,"#526580"),(self.badge,80,12,color)]:
            font = p.font()
            font.setPixelSize(size)
            font.setBold(size != 13)
            p.setFont(font)
            if self.window().property("dark"):
                tint = ["#eef4ff","#b5c7e5","#92b6ff"][[29,55,80].index(y)]
            p.setPen(QColor(tint if self.isEnabled() else "#8694aa"))
            p.drawText(16, y, p.fontMetrics().elidedText(text, Qt.ElideRight, self.width() - (55 if y==29 else 29)))
        if self.bars:
            p.setPen(Qt.NoPen)
            width = (self.width()-32)/12
            for i in range(12):
                p.setBrush(QColor(("#3765ed" if self.isChecked() else "#8daaf3") if i < self.bars else "#e2e8f4"))
                p.drawRoundedRect(QRectF(16+i*width,94,width-3,7),2,2)
        p.end()


class Studio(QWidget):
    output = Signal(str)
    finished = Signal(int)
    found = Signal(int, object)
    stats = Signal(dict)
    completed = Signal(str,object)

    def __init__(self):
        super().__init__()
        self.setObjectName("window")
        self.setWindowTitle("Colab Bridge")
        self.setWindowIcon(QIcon(str(ROOT/"colab.ico")))
        self.setStyleSheet(STYLE)
        self.setMinimumSize(590, 510)
        self.resize(990, min(815, QApplication.primaryScreen().availableGeometry().height()-65))
        self.buffer = self.speed = ""
        self.job = self.proc = self.info = self.selected = None
        self.prefs = QSettings(str(cli.state_dir() / "studio.ini"), QSettings.IniFormat)
        self.gpu = next((i for i,g in enumerate(GPUS) if g[2]==self.prefs.value("gpu")),0)
        self.last_wait = self.prefs.value("wait","3h")
        self.last_ram = self.prefs.value("ram",False,type=bool)
        self.page, self.tiles = 0, []
        self.pending = self.cancelled = False
        self.api_only = False
        self.client = self.prefs.value("client","T3 Code")
        if self.client not in bridge.CLIENTS:
            self.client = "T3 Code"
        self.api_only = self.client not in ("T3 Code","OpenCode")
        self.exit_after_down = False
        self.retry_at = 0
        self.transcript = []
        self.tasks = set()
        self.completed.connect(self.result)
        self.catalog_path = cli.state_dir()/"catalog.json"
        self.remote, self.serial, self.polling = None, 0, False
        self.session = cli.load_state().get("session") or cli.DEFAULT_SESSION
        self.started = None
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(0,0,0,0)
        self.layout_.setSpacing(0)
        head, h = panel(True,"header")
        h.addWidget(label("◈  Colab Bridge","brand"))
        h.addStretch()
        self.balance = label("")
        h.addWidget(self.balance)
        self.back = button("Gráficas", self.back_to_gpu, "flat")
        h.addWidget(self.back)
        self.login = button("Conectar Google",lambda:self.run(["login"]))
        h.addWidget(self.login)
        self.release = button("Liberar GPU", self.down,"danger")
        h.addWidget(self.release)
        self.layout_.addWidget(head)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.layout_.addWidget(self.scroll,1)
        footer, f = panel()
        self.alert = label("","alert",True)
        self.alert.hide()
        f.addWidget(self.alert)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        f.addWidget(self.progress)
        self.hint = label("", "small",True)
        self.hint.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        self.action = button("", self.next, "primary")
        self.action.setMaximumWidth(255)
        self.cancel = button("Cancelar", self.stop,"danger")
        f.addLayout(row(self.hint,self.cancel,self.action))
        self.auth = QLineEdit()
        self.auth.setEchoMode(QLineEdit.Password)
        self.auth.setPlaceholderText("Pega el código de Google")
        self.auth.returnPressed.connect(self.send)
        self.authbar, a = panel(True)
        self.google_link=button("Abrir Google",lambda:QDesktopServices.openUrl(QUrl(self.url)))
        a.addWidget(self.google_link)
        a.addWidget(self.auth)
        a.addWidget(button("Enviar",self.send))
        self.authbar.hide()
        f.addWidget(self.authbar)
        self.layout_.addWidget(footer)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(1200)
        self.log.setFixedHeight(136)
        self.log.hide()
        self.layout_.addWidget(self.log)
        self.details = button("Ver actividad",self.toggle,"flat")
        self.help_btn = button("Guía paso a paso",self.guide,"flat")
        self.options = QPushButton("Opciones")
        menu = QMenu(self.options)
        self.options.setMenu(menu)
        for title, cmd in [("Estado","status"),("Registros","logs"),("Configurar OpenCode","configure"),("Diagnóstico","doctor"),("Preparar","setup")]:
            menu.addAction(title,lambda checked=False,c=cmd:self.extra(c))
        self.config_action = menu.actions()[2]
        menu.addSeparator()
        for title,key,default in [("Tema oscuro","dark",False),("Liberar GPU al cerrar","auto_down",False),
                                  ("Reconectar SSH","reconnect",True),("Buscar versiones al abrir","updates",True),
                                  ("Actualizar catálogo al abrir","catalog",True)]:
            action=menu.addAction(title)
            action.setCheckable(True)
            action.setChecked(self.prefs.value(key,default,type=bool))
            action.toggled.connect(lambda checked,k=key:self.preference(k,checked))
        menu.addAction("Actualizar catálogo",lambda:self.sync(False))
        menu.addAction("Buscar actualizaciones",lambda:self.check_version(False))
        self.layout_.addLayout(row(self.details,self.help_btn,None,self.options))
        self.preference("dark",self.prefs.value("dark",False,type=bool))
        self.output.connect(self.consume)
        self.finished.connect(self.done)
        self.found.connect(self.results)
        self.stats.connect(self.metrics)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(1000)
        self.show_page(0)
        if self.prefs.value("updates",True,type=bool) and not os.getenv("BRIDGE_OFFLINE"):
            QTimer.singleShot(100,lambda:self.check_version(True))
        if self.prefs.value("catalog",True,type=bool) and not os.getenv("BRIDGE_OFFLINE"):
            QTimer.singleShot(200,lambda:self.sync(True))
        previous=cli.load_state()
        if previous.get("active") and previous.get("tunnel_mode")=="ssh" and previous.get("api_key"):
            self.hint.setText("Comprobando la sesión anterior…")
            self.recover(previous)
        elif self.prefs.value("reserved",False,type=bool):
            self.pending=True
            self.hint.setText("Posible VM pendiente. Pulsa Buscar GPU para reutilizarla o comprueba Estado en Opciones.")

    def preference(self,key,value):
        self.prefs.setValue(key,value)
        if key=="dark":
            self.setProperty("dark",value)
            self.setStyleSheet(STYLE + ("""
                QWidget {color:#ebf1ff}
                QWidget#window,QScrollArea,QWidget#body,QDialog {background:#101827}
                QFrame#panel,QFrame#header,QMenu,QMenu::item,QTextBrowser,QPlainTextEdit,QLineEdit,QComboBox,QPushButton,QComboBox QAbstractItemView {background:#1b283f;color:#e3ecff;border-color:#374761}
                QLabel#small,QPushButton#flat {color:#bacbe4}
                QLabel#tag {color:#98baff}
                QPushButton#danger {color:#ffa798}
                QPushButton#tile:checked,QPushButton:hover,QMenu::item:selected,QComboBox#wait:hover,QComboBox#wait:focus,QComboBox#wait:on,QComboBox:hover,QLineEdit:focus {background:#263e65;color:white}
                QPushButton:disabled {background:#202c40;color:#8896ab}
            """ if value else ""))

    def choose_client(self,name):
        self.client=name
        self.api_only=name not in ("T3 Code","OpenCode")
        self.tip.setText(bridge.CLIENTS[name])
        self.controls()

    def guide(self):
        dialog=QDialog(self)
        dialog.setWindowTitle("Guía paso a paso · Cuándo intervienes tú")
        dialog.resize(570,530)
        layout=QVBoxLayout(dialog)
        picker=combo(list(bridge.CLIENTS))
        picker.setCurrentText(self.client)
        layout.addWidget(picker)
        body=QTextBrowser()
        layout.addWidget(body)
        def display():
            body.setPlainText(bridge.guide(picker.currentText(),[int(self.login.text()=="Google conectado"),2,3][self.page]))
        picker.currentTextChanged.connect(display)
        display()
        layout.addWidget(button("Entendido",dialog.accept,"primary"))
        dialog.exec()

    def background(self,kind,fn):
        if kind in self.tasks:
            return
        self.tasks.add(kind)
        def worker():
            try:
                data=fn()
            except Exception as exc:
                data=exc
            self.completed.emit(kind,data)
        threading.Thread(target=worker,daemon=True).start()

    def sync(self,silent):
        self.background("catalog" if silent else "catalog-manual",lambda:bridge.sync_catalog(self.catalog_path))

    def check_version(self,silent):
        self.background("version" if silent else "version-manual",lambda:bridge.latest(cli.VERSION))

    def recover(self,st):
        def check():
            exe=cli.colab_exe()
            if not exe.exists():
                raise ValueError("Falta el cliente de Colab.")
            res=cli.run_capture(cli.colab_command(exe,"sessions"),env=cli.colab_env(),timeout=30)
            if res.returncode or st["session"] not in cli.parse_sessions(res.stdout):
                raise ValueError("No se pudo confirmar la sesión anterior. Comprueba Estado.")
            _,_,info=cli.run_remote(cli.REMOTE_AGENT,st["session"],{"action":"status"},exe,timeout=45,echo=False)
            if not info or not info.get("server_running") or st.get("resolved_model_id") not in info.get("model_ids",[]):
                raise ValueError("Vuelve a elegir un modelo en la VM activa.")
            return st,info,cli.check_endpoint(st["tunnel_url"],st["api_key"],st["alias"])["ok"]
        self.background("recover",check)

    def result(self,kind,data):
        self.tasks.discard(kind)
        if kind=="chat":
            self.chat_send.setEnabled(True)
            if isinstance(data,Exception):
                self.history.appendPlainText("Error de chat. Comprueba la conexión y vuelve a intentarlo.")
                return
            reply,speed=data
            self.history.appendPlainText("Modelo · "+reply)
            self.transcript.extend([{"role":"user","content":self.last_question},{"role":"assistant","content":reply}])
            self.transcript=self.transcript[-12:]
            if speed:
                self.speed=f"{speed:.1f} tokens/s en el chat"
            return
        if isinstance(data,Exception):
            if kind not in ("catalog","version"):
                self.error(str(data))
            return
        if kind=="recover" and not self.job and self.page==0 and not self.pending:
            st,self.info,online=data
            self.client=st.get("client","T3 Code")
            if self.client not in bridge.CLIENTS:
                self.client="T3 Code"
            self.api_only=self.client not in ("OpenCode","T3 Code")
            self.started=time.monotonic()
            self.selected=(models.Model(st["display_name"],st["repo"],st["model_file"],"Recuperado",0,0,st["context"]),st["context"])
            self.buffer="TOOLS=ok" if st.get("tools_ok") else ""
            self.show_page(2)
            self.hint.setText("Sesión recuperada. "+bridge.CLIENTS[self.client])
            if not online:
                self.server_label.setText("Túnel sin confirmar")
                if self.prefs.value("reconnect",True,type=bool):
                    self.run(["reconnect"])
        elif kind=="catalog-manual":
            self.hint.setText(f"Catálogo actualizado · {data} perfiles. Vuelve a abrir el catálogo.")
        elif kind.startswith("version"):
            if data and not self.job:
                if os.name!="nt":
                    QDesktopServices.openUrl(QUrl("https://github.com/"+bridge.REPO+"/releases/latest"))
                elif QMessageBox.question(self,"Nueva versión",f"¿Descargar y verificar {data['tag_name']} en una carpeta nueva?")==QMessageBox.Yes:
                    self.hint.setText("Descargando actualización…")
                    self.background("download",lambda:bridge.download(data))
            elif kind=="version-manual":
                self.hint.setText("Estás al día · "+cli.VERSION)
        elif kind=="download":
            self.hint.setText("Actualización verificada. Cierra esta versión y abre el nuevo ejecutable.")
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(data)))

    def chat(self):
        if "chat" in self.tasks:
            return self.chat_dialog.show()
        dialog=self.chat_dialog=QDialog(self)
        dialog.setWindowTitle("Prueba de chat · "+self.client)
        dialog.resize(550,420)
        layout=QVBoxLayout(dialog)
        self.history=QPlainTextEdit()
        self.history.setReadOnly(True)
        for msg in self.transcript:
            self.history.appendPlainText(msg["role"]+" · "+msg["content"])
        layout.addWidget(self.history)
        question=QLineEdit()
        question.setPlaceholderText("Mensaje para la VM de Colab")
        def submit():
            if not question.text().strip() or "chat" in self.tasks:
                return
            self.last_question=question.text().strip()
            self.history.appendPlainText("Tú · "+self.last_question)
            question.clear()
            self.chat_send.setEnabled(False)
            st=self.connection
            payload={"messages":self.transcript+[{"role":"user","content":self.last_question}],
                     "model":st["resolved_model_id"],"max_tokens":1024,"stream":False}
            def send():
                status,body,_=cli.http_json(st["tunnel_url"].rstrip("/")+"/chat/completions",st["api_key"],timeout=240,method="POST",payload=payload)
                if status!=200:
                    raise ValueError("Chat sin respuesta")
                reply=body["choices"][0]["message"]["content"]
                if not reply:
                    raise ValueError("Respuesta vacía")
                return reply,(body.get("timings") or {}).get("predicted_per_second")
            self.background("chat",send)
        self.chat_send=button("Enviar",submit,"primary")
        question.returnPressed.connect(submit)
        layout.addLayout(row(question,self.chat_send))
        dialog.exec()

    def toggle(self):
        self.log.setVisible(self.log.isHidden())
        self.details.setText("Ver actividad" if self.log.isHidden() else "Ocultar actividad")

    def extra(self,cmd):
        if self.log.isHidden():
            self.toggle()
        self.run([cmd])

    def show_page(self, page):
        self.serial += 1
        self.page = page
        self.tiles = []
        self.alert.hide()
        self.body = QWidget()
        self.body.setObjectName("body")
        self.box = QVBoxLayout(self.body)
        self.box.setContentsMargins(30,18,30,18)
        self.box.setSpacing(15)
        self.scroll.setWidget(self.body)
        steps = QHBoxLayout()
        for i,text in enumerate(["Gráfica","Modelo","Conexión"]):
            steps.addWidget(label(("✓  " if i<page else f"0{i+1}   ")+text,"pill" if i==page else "small"))
            if i<2:
                line = QFrame()
                line.setFixedHeight(1)
                line.setStyleSheet("background:#d4deed")
                steps.addWidget(line,1)
        self.box.addLayout(steps)
        header = QVBoxLayout()
        header.addWidget(label(["GOOGLE COLAB","MÁQUINA CONECTADA","LLAMA.CPP   /   SSH"][page],"tag"))
        header.addWidget(label(["Elige tu gráfica","Elige un modelo","Tu sesión"][page],"title"))
        self.subtitle = label("Elige una GPU o deja que Colab pruebe varias en orden.", "small",True)
        header.addWidget(self.subtitle)
        top = QHBoxLayout()
        top.addLayout(header,1)
        self.art = Chip()
        top.addWidget(self.art)
        self.box.addLayout(top)
        self.grid = QGridLayout()
        self.grid.setSpacing(12)
        self.action.setText(["Buscar GPU   →","Instalar y conectar   →","Abrir T3 Code   ↗"][page])
        if page==0:
            self.gpu_page()
        elif page==1:
            self.model_page()
        else:
            self.connected()
        self.box.addStretch()
        self.controls()
        self.reflow()

    def gpu_page(self):
        self.box.addLayout(self.grid)
        for i,(name,mem,_) in enumerate(GPUS):
            tile = Tile(name,mem+" de VRAM",[12,10,10,12,3,2][i],"SELECCIÓN FLEXIBLE" if not i else "NVIDIA")
            tile.clicked.connect(lambda checked=False,n=i:self.pick(n))
            self.tiles.append(tile)
        self.pick(self.gpu)
        opt, l = panel()
        self.wait = WaitCombo()
        self.wait.setCurrentText(getattr(self,"last_wait","3h"))
        self.ram = QCheckBox("RAM ampliada")
        self.ram.setChecked(getattr(self,"last_ram",False))
        l.addLayout(row(label("Espera máxima","section"), self.wait, None,self.ram))
        self.destination = WaitCombo()
        self.destination.clear()
        self.destination.setAccessibleName("Conexión")
        self.destination.addItems(list(bridge.CLIENTS))
        self.destination.setCurrentText(self.client)
        self.destination.currentTextChanged.connect(self.choose_client)
        l.addLayout(row(label("Conexión","section"),self.destination,None))
        self.tip = label(bridge.CLIENTS[self.client],"small",True)
        l.addWidget(self.tip)
        self.drive = QCheckBox("Montar Google Drive y conservar los modelos allí")
        l.addWidget(self.drive)
        l.addWidget(label("La sesión consume unidades desde la asignación. Si ya existe la sesión "+self.session+", se reutilizará.", "small",True))
        self.automatic = QCheckBox("Instalar el modelo sugerido sin preguntarme al recibir la GPU")
        l.addWidget(self.automatic)
        self.box.addWidget(opt)
        self.hint.setText("Primera vez: conecta tu cuenta de Google. Necesitarás saldo de Colab.")

    def pick(self,n):
        self.gpu = n
        for i,t in enumerate(self.tiles):
            t.setChecked(i==n)
        self.subtitle.setText("Se probarán A100, H100 y G4 en ese orden. Recibirás una sola GPU." if not n else
                              f"Solicitarás una {GPUS[n][0]}. Comprobaremos la VRAM real antes de instalar.")

    def model_page(self):
        self.selected = None
        self.remote = None
        self.subtitle.setText(f"{self.info['gpu_name']}   ·   {self.available():.1f} GiB para elegir modelo (estimación)")
        self.quant = combo(["Q4_K_M","Q6_K"])
        self.context = combo(["Auto","4096","8192","16384","32768","65536","131072"])
        self.category = combo(["Todos","Programación","Razonamiento","General","Visión"])
        self.vision = QCheckBox("Visión")
        self.vision.setChecked(True)
        self.box.addLayout(row(self.category,self.quant,label("Contexto"),self.context,None,self.vision))
        self.query = QLineEdit()
        self.query.setPlaceholderText("Buscar en Hugging Face o pegar URL de repositorio GGUF")
        self.query.returnPressed.connect(self.lookup)
        self.box.addLayout(row(self.query,button("Buscar",self.lookup),button("Catálogo", self.reset)))
        self.note = label("","small",True)
        self.box.addWidget(self.note)
        self.box.addLayout(self.grid)
        for w in [self.quant,self.context,self.category]:
            w.currentIndexChanged.connect(self.refresh)
        self.vision.toggled.connect(self.refresh)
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
        self.note.setText("Consultando Hugging Face…")
        def fetch():
            try:
                data = models.search(query)
            except Exception as exc:
                data = str(exc)
            self.found.emit(serial,data)
        threading.Thread(target=fetch,daemon=True).start()

    def results(self,serial,data):
        if serial!=self.serial or self.page!=1 or self.job:
            return
        if isinstance(data,str) or not data:
            self.note.setText("Sin archivos GGUF públicos completos. Revisa la búsqueda o la conexión.")
            return
        self.remote = data
        self.refresh()

    def refresh(self):
        for tile in self.tiles:
            self.grid.removeWidget(tile)
            tile.hide()
            tile.deleteLater()
        self.tiles = []
        self.selected = None
        self.action.setEnabled(False)
        self.hint.setText("Selecciona un modelo que quepa en la GPU.")
        self.quant.setEnabled(not self.remote)
        self.category.setEnabled(not self.remote)
        self.note.setText("Estimación de memoria con pesos, caché y margen. La compatibilidad se prueba al instalar." if not self.remote else
                          "Resultados externos sin validar. Solo GGUF públicos de un archivo. Revisa la licencia antes de instalar.")
        if self.remote and isinstance(self.remote[0],str):
            for repo in self.remote:
                t = Tile(repo.split("/")[-1],repo.split("/")[0],badge="Ver archivos  →")
                t.clicked.connect(lambda checked=False,r=repo:self.open_repo(r))
                self.tiles.append(t)
        else:
            items = self.remote or list(models.catalog(self.quant.currentText(),self.catalog_path))
            # Perfil verificado con una lectura real desde OpenCode en una T4.
            if not self.remote and "T4" in self.info["gpu_name"].split() and self.quant.currentText()=="Q4_K_M":
                items.sort(key=lambda m: m.repo != "unsloth/Qwen3-8B-GGUF")
            category = self.category.currentText()
            first = None
            for m in items:
                if not self.remote and category not in ("Todos",m.category) and not (category=="Visión" and m.projection):
                    continue
                ctx = m.context(self.available(),self.vision.isChecked(),0 if not self.context.currentIndex() else int(self.context.currentText()))
                badge = "No cabe o supera el contexto" if not ctx else f"{ctx:,} tokens" + ("   ·   Visión" if m.projection and self.vision.isChecked() else "")
                if ctx and first is None and not self.remote:
                    first = (len(self.tiles),m,ctx)
                    badge = "Sugerido   ·   " + badge
                t = Tile(m.name,f"{m.size:.2f} GiB   ·   {m.category}",badge=badge)
                t.setEnabled(bool(ctx))
                t.clicked.connect(lambda checked=False,n=len(self.tiles),model=m,c=ctx:self.choose(n,model,c))
                self.tiles.append(t)
            if first:
                self.choose(*first)
        self.reflow()

    def open_repo(self,repo):
        self.query.setText(repo)
        self.lookup()

    def choose(self,i,m,ctx):
        self.selected = m,ctx
        for n,t in enumerate(self.tiles):
            t.setChecked(n==i)
        self.hint.setText(f"{m.name}   ·   {m.memory(ctx,self.vision.isChecked()):.1f} GiB estimados con contexto")
        self.action.setEnabled(not self.job)

    def reflow(self):
        cols = 3 if self.width()>=900 else 2
        self.art.setVisible(self.width()>=700)
        for i,t in enumerate(self.tiles):
            self.grid.addWidget(t,i//cols,i%cols)
        for i in range(3):
            self.grid.setColumnStretch(i,int(i<cols))
        self.balance.setVisible(self.width()>815)
        self.back.setText("Gráficas" if self.width()>700 else "←")
        self.login.setVisible(self.width()>700 or self.page==0)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,"grid"):
            self.reflow()

    def connected(self):
        st = cli.load_state()
        self.subtitle.setText(st.get("display_name",self.selected[0].name))
        card,l = panel()
        self.server_label = label("Servidor conectado","section")
        l.addWidget(self.server_label)
        l.addWidget(label(st.get("tunnel_url",""),"small",True))
        self.usage = label(self.info["gpu_name"],"section",True)
        l.addWidget(self.usage)
        self.gauge = QProgressBar()
        self.gauge.setRange(0,100)
        self.gauge.setTextVisible(False)
        l.addWidget(self.gauge)
        self.elapsed = label("")
        l.addWidget(self.elapsed)
        chat_status="Chat verificado" if st.get("chat_ok") else "Chat por comprobar"
        l.addWidget(label(f"Contexto  {st.get('context','—')} tokens     ·     {chat_status}     ·     Herramientas " +
                          ("verificadas" if "TOOLS=ok" in self.buffer else "sin confirmar"),"small",True))
        if self.api_only:
            self.action.setText("Copiar URL de la API")
        else:
            l.addWidget(label("OpenCode reconoce el modelo." if "OpenCode reconoce" in self.buffer else
                              "Configuración guardada. OpenCode aún no ha confirmado el modelo.","small",True))
        self.connection = st
        l.addWidget(label("Modelo  " + st.get("resolved_model_id", st.get("alias","")), "small", True))
        l.addLayout(row(button("Copiar URL",lambda:self.copy_field("tunnel_url")),
                        button("Copiar modelo",lambda:self.copy_field("resolved_model_id")),
                        button("Copiar clave",lambda:self.copy_field("api_key")),None))
        l.addLayout(row(button("Cambiar modelo",lambda:self.show_page(1)),button("Actualizar datos",self.poll),None))
        self.box.addWidget(card)
        self.hardware = label("Consultando temperatura y uso…","small",True)
        l.addWidget(self.hardware)
        self.cost = label("Consumo de la cuenta pendiente","small",True)
        l.addWidget(self.cost)
        self.box.addWidget(label(bridge.CLIENTS[self.client],"small",True))
        self.box.addLayout(row(button("Probar chat",self.chat),button("Recuperar SSH",lambda:self.run(["reconnect"])),None))
        self.hint.setText("En T3 Code, actualiza OpenCode en Settings → Providers y selecciona el modelo de Colab.")
        if self.api_only:
            self.hint.setText("Pega la URL base, el modelo y la clave en tu cliente local. OpenCode queda sin cambios.")
        elif self.client=="OpenCode":
            self.action.setText("Abrir OpenCode")
            self.hint.setText("Elige la carpeta de tu proyecto. En OpenCode escribe /models y selecciona Colab.")
            l.addWidget(button("Copiar comando de prueba",self.copy_test))
        self.poll()

    def copy_field(self,field):
        value = self.connection.get(field)
        if not value:
            return self.error("Dato de conexión no disponible.")
        clipboard = QApplication.clipboard()
        clipboard.setText(value)
        self.hint.setText("Copiado al portapapeles.")
        if field == "api_key":
            self.hint.setText("Clave copiada durante 45 s. Puede permanecer en el historial del portapapeles.")
            def clear_key():
                if clipboard.text() == value:
                    clipboard.clear()
            QTimer.singleShot(45000,clear_key)

    def poll(self):
        if self.polling or self.job or not cli.colab_exe().exists():
            return
        self.polling = True
        page = self.page
        def read():
            data = {}
            try:
                exe = cli.colab_exe()
                usage = cli.run_capture(cli.colab_command(exe,"usage"),timeout=20,env=cli.colab_env())
                data["usage"]=bridge.usage(usage.stdout)
                m = re.search(r"balance:\s*([\d.]+)",usage.stdout)
                if m:
                    data["balance"] = m[1]
                if page==2:
                    _,_,info = cli.run_remote(cli.REMOTE_AGENT,self.session,{"action":"status"},exe,timeout=45,echo=False)
                    data["info"] = info or {}
                    st = cli.load_state()
                    data["online"] = bool(st.get("tunnel_url") and cli.check_endpoint(st["tunnel_url"],st["api_key"],st["alias"])["ok"])
            except Exception:
                data["online"] = False
            self.stats.emit(data)
        threading.Thread(target=read,daemon=True).start()

    def metrics(self,data):
        self.polling = False
        if data.get("balance"):
            self.balance.setText(data["balance"]+" unidades")
        if self.page!=2 or self.job:
            return
        if data.get("usage"):
            self.cost.setText(data["usage"]+" · estimación de la cuenta")
        if "online" in data:
            self.subtitle.setText(self.selected[0].name if data["online"] else "Sin respuesta del servidor. Comprueba el estado.")
            self.server_label.setText("Servidor conectado" if data["online"] else "Conexión sin confirmar")
        info = data.get("info",{})
        if not data.get("online") and info.get("server_running") and self.prefs.value("reconnect",True,type=bool) and time.monotonic()>self.retry_at:
            self.retry_at=time.monotonic()+90
            self.run(["reconnect"])
        if info.get("temperature") is not None:
            self.hardware.setText(f"Temperatura  {info['temperature']} °C     ·     GPU  {info['utilization']} %")
        if info.get("vram_gib") and info.get("free_gib") is not None:
            self.info = info
            total = info["vram_gib"]
            used = total-info["free_gib"]
            self.usage.setText(f"{info['gpu_name']}   ·   {used:.1f} de {total:.1f} GiB en uso")
            self.gauge.setValue(round(100*used/total))

    def tick(self):
        if self.job:
            self.hint.setText(self.stage + f"   ·   {int(time.monotonic()-self.since)} s")
        elif self.page==2:
            secs = int(time.monotonic() - (self.started or time.monotonic()))
            self.elapsed.setText(f"Tiempo desde la detección   {secs//3600:02}:{secs//60%60:02}:{secs%60:02}    ·    {self.speed}")
            if secs%60==0:
                self.poll()

    def next(self):
        if self.page==0:
            if not cli._ssh_exe() or not cli._ssh_keygen():
                self.error("Activa Cliente OpenSSH en las características opcionales de Windows antes de reservar.")
                return
            self.last_wait,self.last_ram = self.wait.currentText(),self.ram.isChecked()
            self.install_auto = self.automatic.isChecked()
            self.choose_client(self.destination.currentText())
            self.use_drive = self.drive.isChecked()
            if self.use_drive and QMessageBox.question(self,"Autorizar Google Drive",
                    "La VM tendrá acceso a tu Drive. Los modelos ocuparán espacio en MyDrive/ColabBridge. ¿Continuar?")!=QMessageBox.Yes:
                return
            self.prefs.setValue("client",self.client)
            self.prefs.setValue("gpu",GPUS[self.gpu][2])
            self.prefs.setValue("wait",self.last_wait)
            self.prefs.setValue("ram",self.last_ram)
            self.pending = True
            self.prefs.setValue("reserved",True)
            self.prefs.sync()
            self.run(["reserve","--gpu",GPUS[self.gpu][2],"--max-wait",self.last_wait,
                      *(["--high-mem"] if self.last_ram else [])])
        elif self.page==1 and self.selected:
            m,ctx = self.selected
            args = m.args(ctx,self.vision.isChecked())
            args.extend(["--secure","--client",self.client])
            if getattr(self,"use_drive",False):
                args.append("--drive")
            if self.api_only:
                args.append("--no-configure")
            self.run(args)
        elif self.page==2:
            if self.client=="OpenCode":
                self.open_opencode()
            elif self.api_only:
                self.copy_field("tunnel_url")
            else:
                self.open_t3()

    def copy_test(self):
        QApplication.clipboard().setText('opencode run -m colab/'+self.connection["alias"]+' "Calcula 17 por 3"')
        self.hint.setText("Comando copiado. Ejecútalo en una terminal del proyecto.")

    def open_opencode(self):
        exe=shutil.which("opencode")
        if not exe:
            return self.error("Instala OpenCode y reinicia Colab Bridge para detectarlo.")
        directory=QFileDialog.getExistingDirectory(self,"Proyecto para OpenCode")
        if not directory:
            return
        try:
            if os.name=="nt":
                subprocess.Popen([exe],cwd=directory,creationflags=subprocess.CREATE_NEW_CONSOLE)
            elif sys.platform=="darwin":
                subprocess.Popen(["open","-a","Terminal",directory])
                self.hint.setText("En Terminal ejecuta opencode y selecciona el modelo con /models.")
            else:
                terminal=shutil.which("x-terminal-emulator") or shutil.which("xterm")
                if not terminal:
                    return self.error("Abre una terminal en tu proyecto y ejecuta opencode.")
                subprocess.Popen([terminal,"-e",exe],cwd=directory)
        except OSError as exc:
            self.error(str(exc))

    def open_t3(self):
        if os.name!="nt":
            if sys.platform=="darwin":
                subprocess.Popen(["open","-a","T3 Code"])
            elif shutil.which("t3code"):
                subprocess.Popen(["t3code"])
            else:
                self.error("Abre T3 Code desde el menú de aplicaciones.")
            return
        folder = Path(os.getenv("LOCALAPPDATA","."))/"Programs"/"t3code"
        exe = next(folder.glob("T3 Code*.exe"),None) or shutil.which("t3code")
        if not exe:
            exe,_ = QFileDialog.getOpenFileName(self,"Selecciona T3 Code","","T3 Code (*.exe)")
        if exe:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(exe)))

    def back_to_gpu(self):
        if QMessageBox.question(self,"Volver","La sesión seguirá activa si existe. Para pedir otra GPU, primero libera la actual. ¿Volver a la selección?")==QMessageBox.Yes:
            self.show_page(0)

    def controls(self):
        busy = bool(self.job)
        self.back.setVisible(self.page!=0)
        self.back.setEnabled(not busy)
        self.body.setEnabled(not busy)
        for w in [self.login,self.release]:
            w.setEnabled(not busy)
        self.config_action.setEnabled(not busy and not self.api_only)
        self.options.setEnabled(not busy)
        self.action.setVisible(not busy)
        self.action.setEnabled(self.page!=1 or bool(self.selected))
        self.cancel.setVisible(busy)
        self.progress.setVisible(busy)

    def run(self,args):
        if self.job:
            return
        self.job = args[0]
        if self.job in ("reserve","up"):
            args = [*args,"--session",self.session]
        self.stage = {"reserve":"Buscando GPU en Colab","up":"Preparando la máquina","down":"Liberando GPU",
                      "login":"Conectando con Google"}.get(self.job,"Consultando el servicio")
        self.since = time.monotonic()
        self.buffer = ""
        self.cancelled = False
        self.progress.setRange(0,0)
        self.alert.hide()
        self.controls()
        self.tick()
        def worker():
            code = 1
            try:
                self.proc = subprocess.Popen([str(PY),"-u",str(ROOT/"colab_t3.py"),*args],
                    cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                    env=cli.colab_env(),creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),
                    start_new_session=os.name!="nt")
                with self.proc as proc:
                    decoder = codecs.getincrementaldecoder("utf-8")("replace")
                    while chunk := proc.stdout.read1(8192):
                        self.output.emit(decoder.decode(chunk))
                    code = proc.wait()
            except Exception as exc:
                self.output.emit(str(exc))
            self.finished.emit(code)
        threading.Thread(target=worker,daemon=True).start()

    def consume(self,text):
        text = cli.ANSI_RE.sub("",text)
        self.buffer += text
        prompt="Press Enter after you have granted access"
        if prompt in self.buffer:
            self.buffer=self.buffer.replace(prompt,"")
            links=re.findall(r"https://[\w.-]+\.google\.com/\S+",self.buffer)
            if links:
                self.url=links[-1]
                self.authbar.show()
                self.auth.setEnabled(False)
                self.auth.setPlaceholderText("Tras autorizar Drive, pulsa Enviar")
                self.stage="Autoriza Drive en el navegador y pulsa Enviar"
            else:
                self.google_link.hide()
                self.error("Abre el enlace de Drive en Ver actividad y pulsa Enviar tras autorizar.")
                self.authbar.show()
                self.auth.setEnabled(False)
        self.log.moveCursor(QTextCursor.End)
        self.log.insertPlainText(re.sub(r"https://accounts\.google\.com/\S+", "[Google OAuth]", text))
        if "Enter the authorization code:" in self.buffer:
            matches = re.findall(r"https://accounts\.google\.com/\S+",self.buffer)
            if matches and self.authbar.isHidden():
                self.url = matches[-1]
                self.authbar.show()
                self.auth.setFocus()
                self.stage = "Autoriza tu cuenta en Google y pega el código"
                self.buffer = self.buffer.replace("Enter the authorization code:","")
        for marker,stage in [("Solicitando ","Solicitando GPU"),("sin capacidad","Esperando disponibilidad"),
              ("no capacity","Esperando disponibilidad"),("Preparando la VM","Preparando llama.cpp para CUDA"),
              (" :: ","Descargando pesos"),("Iniciando llama-server","Cargando el modelo en la GPU"),
              ("Abriendo tunel","Abriendo el túnel SSH"),("Probando una peticion","Probando el chat"),
              ("Validando herramientas","Validando herramientas"),("Configuracion de OpenCode","Configurando OpenCode")]:
            if marker in text:
                self.stage = stage
                self.progress.setRange(0,0)
        transfer = re.findall(r"TRANSFER_GIB=([\d.]+)",text)
        if transfer and self.selected and "Iniciando llama-server" not in self.buffer:
            size = self.selected[0].size
            value = float(transfer[-1])
            self.stage = f"Descarga parcial   ·   {value:.1f} GiB"
            self.progress.setRange(0,100)
            if size:
                self.progress.setValue(min(99,round(100*value/size)))
        self.tick()

    def send(self):
        if self.proc and (self.auth.text().strip() or not self.auth.isEnabled()):
            try:
                self.proc.stdin.write((self.auth.text().strip()+"\n").encode())
                self.proc.stdin.flush()
                self.stage = "Validando autorización"
            except OSError:
                self.error("Google no recibió el código. Vuelve a conectar.")
            self.auth.clear()
            self.auth.setEnabled(True)
            self.auth.setPlaceholderText("Pega el código de Google")
            self.authbar.hide()

    def error(self,text):
        self.alert.setText(text[:340])
        self.alert.show()

    def done(self,code):
        job,self.job,self.proc = self.job,None,None
        self.google_link.show()
        self.auth.setEnabled(True)
        self.auth.setPlaceholderText("Pega el código de Google")
        self.auth.clear()
        self.authbar.hide()
        self.controls()
        self.hint.setText("Consulta la actividad para ver los detalles.")
        if code or self.cancelled:
            self.exit_after_down=False
            detail = self.buffer.split("ERROR: ")[-1].strip().splitlines()
            msg = "Operación cancelada." if self.cancelled else (detail[0][:175] if detail else "Operación fallida.")
            if job in ("up","reserve","down"):
                msg += " La GPU podría seguir activa. Comprueba Estado o pulsa Liberar GPU."
            self.error(msg)
            return
        if job=="reserve":
            rows = re.findall(r"GPU_INFO=(.+)",self.buffer)
            if not rows:
                self.error("No se pudo leer la GPU. Comprueba la sesión o libérala.")
                return
            self.info = json.loads(rows[-1])
            self.started = time.monotonic()
            self.show_page(1)
            if self.install_auto and self.selected:
                self.next()
            else:
                self.poll()
        elif job=="up":
            self.transcript=[]
            speed = re.findall(r"SPEED=([\d.]+)",self.buffer)
            self.speed = (speed[-1]+" tokens/s en la prueba") if speed else "Velocidad no disponible"
            self.show_page(2)
        elif job=="down":
            self.info = None
            self.pending = False
            self.prefs.setValue("reserved",False)
            self.connection={}
            self.transcript=[]
            if self.exit_after_down:
                self.close()
                return
            self.show_page(0)
            self.hint.setText("Sesión detenida en Colab.")
        elif job=="reconnect":
            self.hint.setText("Túnel recuperado.")
            self.poll()
        elif job=="login":
            self.login.setText("Google conectado")
            self.hint.setText("Cuenta vinculada. Ya puedes buscar una GPU.")
            self.poll()
        else:
            self.hint.setText("Operación completada. Consulta la actividad.")

    def down(self):
        if QMessageBox.question(self,"Liberar GPU",f"¿Detener {self.session} en Colab? Se perderán los archivos temporales de la VM.")==QMessageBox.Yes:
            self.run(["down","--session",self.session])

    def stop(self):
        if not self.proc or self.proc.poll() is not None:
            return
        if QMessageBox.question(self,"Cancelar","¿Detener la operación local? La VM puede seguir consumiendo unidades hasta que pulses Liberar GPU.")==QMessageBox.Yes:
            self.cancelled = True
            pid = self.proc.pid
            if os.name=="nt":
                threading.Thread(target=lambda:cli.run_capture(["taskkill","/PID",str(pid),"/T","/F"]),daemon=True).start()
            else:
                import signal
                os.killpg(pid,signal.SIGTERM)

    def closeEvent(self,event):
        if self.job:
            self.stop()
            event.ignore()
        elif self.pending or self.info or cli.load_state().get("active"):
            if self.prefs.value("auto_down",False,type=bool) and (self.info or cli.load_state().get("active")):
                event.ignore()
                self.exit_after_down=True
                self.run(["down","--session",self.session])
                return
            if QMessageBox.question(self,"Sesión de Colab","¿Cerrar y mantener la sesión activa? Puede consumir unidades. Elige No para volver y liberarla.")!=QMessageBox.Yes:
                event.ignore()


def main():
    app = QApplication(sys.argv)
    cli.state_dir().mkdir(exist_ok=True,parents=True)
    lock = QLockFile(str(cli.state_dir()/"studio.lock"))
    if not lock.tryLock(0):
        QMessageBox.information(None,"Colab Bridge","Ya hay un asistente abierto.")
        return 0
    window = Studio()
    window.show()
    return app.exec()


if __name__=="__main__":
    sys.exit(main())
