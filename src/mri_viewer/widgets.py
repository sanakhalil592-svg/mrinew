import numpy as np
from PySide6 import QtCore, QtWidgets, QtGui
from PySide6.QtCore import Signal
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

class ViewportRenderWidget(QVTKRenderWindowInteractor):
    resized = Signal()

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(100, 100)

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(100, 100)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self.resized.emit()


class TransferFunctionWidget(QtWidgets.QWidget):
    changed = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.points = [[0, 0.0], [255, 1.0]]
        self.histogram = None
        self.scalar_range = (0, 255)
        self.setMinimumHeight(110)
        self.setMouseTracking(True)
        self._dragging_idx = -1

    def set_data(self, data, scalar_range):
        self.scalar_range = scalar_range
        if data is None or data.size == 0:
            self.histogram = None
            self.update()
            self.repaint()
            return

        counts, _ = np.histogram(data, bins=100, range=scalar_range)
        maxc = np.max(counts)
        self.histogram = counts.astype(float)
        if maxc > 0:
            self.histogram = np.power(self.histogram / maxc, 0.5)
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h = self.width(), self.height()
        painter.fillRect(self.rect(), QtGui.QColor(30, 30, 30))
        if self.histogram is not None:
            painter.setOpacity(0.3)
            bw = w / len(self.histogram)
            for i, val in enumerate(self.histogram):
                bh = val * h
                painter.fillRect(int(i*bw), int(h-bh), int(bw)+1, int(bh), QtGui.QColor(100, 100, 150))
            painter.setOpacity(1.0)
        painter.setPen(QtGui.QPen(QtGui.QColor(0, 170, 255), 2))
        path = QtGui.QPainterPath()
        # Avoid division by zero when all scalar values are identical.
        rng = max(self.scalar_range[1] - self.scalar_range[0], 1e-8)
        for i, (val, alpha) in enumerate(self.points):
            x = (val - self.scalar_range[0]) / rng * w
            y = (1.0 - alpha) * h
            if i == 0: path.moveTo(x, y)
            else: path.lineTo(x, y)
        painter.drawPath(path)
        for val, alpha in self.points:
            x = (val - self.scalar_range[0]) / rng * w
            y = (1.0 - alpha) * h
            painter.setBrush(QtGui.QColor(255, 255, 255))
            painter.drawEllipse(QtCore.QPointF(x, y), 4, 4)

    def mousePressEvent(self, event):
        w, h = self.width(), self.height()
        ex, ey = event.position().x(), event.position().y()
        rng = max(self.scalar_range[1] - self.scalar_range[0], 1e-8)
        for i, (val, alpha) in enumerate(self.points):
            x = (val - self.scalar_range[0]) / rng * w
            y = (1.0 - alpha) * h
            if abs(x - ex) < 10 and abs(y - ey) < 10:
                self._dragging_idx = i
                return
        new_val = self.scalar_range[0] + (ex / w) * rng
        new_alpha = max(0.0, min(1.0, 1.0 - (ey / h)))
        self.points.append([new_val, new_alpha])
        self.points.sort(key=lambda x: x[0])
        self.update()
        self.changed.emit(self.points)

    def mouseMoveEvent(self, event):
        if self._dragging_idx != -1:
            w, h = self.width(), self.height()
            ex, ey = event.position().x(), event.position().y()
            rng = self.scalar_range[1] - self.scalar_range[0]
            if rng == 0: rng = 1.0
            new_val = self.scalar_range[0] + (ex / w) * rng
            new_alpha = max(0.0, min(1.0, 1.0 - (ey / h)))
            self.points[self._dragging_idx] = [new_val, new_alpha]
            self.points.sort(key=lambda x: x[0])
            self.update()
            self.changed.emit(self.points)

    def mouseReleaseEvent(self, event):
        if self._dragging_idx != -1:
            self.points.sort(key=lambda x: x[0])
            self._dragging_idx = -1
            self.changed.emit(self.points)

    def redraw(self):
        self.update()
