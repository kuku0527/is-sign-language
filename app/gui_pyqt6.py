"""PyQt6 Desktop GUI for IS Sign Language Recognition."""

import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import yaml
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QImage, QPixmap, QFont, QAction
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QComboBox, QTextEdit, QGroupBox,
    QStatusBar, QMenuBar, QSplitter, QFrame, QCheckBox,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection.hand_detector import HandDetector
from src.landmarks.landmark_extractor import LandmarkExtractor
from src.translate.translator import Translator


class RecognitionThread(QThread):
    """Background thread for video capture and recognition."""
    frame_ready = pyqtSignal(np.ndarray, dict)  # display_frame, result_info
    fps_update = pyqtSignal(float)

    def __init__(self, config: dict, model_path: str = None):
        super().__init__()
        self.config = config
        self.model_path = model_path
        self.running = False
        self.paused = False
        self.confidence_threshold = config.get("prediction", {}).get("confidence_threshold", 0.8)

        # Initialize modules
        self.detector = HandDetector(
            model_path=config["detection"]["model"],
            confidence=config["detection"]["confidence_threshold"],
        )
        self.extractor = LandmarkExtractor(
            max_hands=config["landmarks"]["max_hands"],
            min_detection_confidence=config["landmarks"]["min_detection_confidence"],
        )
        self.translator = Translator(voice=config["tts"]["voice"])

        # Load model if available
        self.predictor = None
        if model_path and Path(model_path).exists():
            from src.model.predictor import Predictor
            self.predictor = Predictor(model_path, config=config)

        self.landmark_buffer = deque(maxlen=config["sequence"]["length"])
        self.current_result = None
        self.result_time = 0

    def set_confidence(self, value: float):
        self.confidence_threshold = value

    def run(self):
        self.running = True
        cap = cv2.VideoCapture(self.config["camera"]["device_id"])
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config["camera"]["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config["camera"]["height"])

        fps_time = time.time()
        fps_count = 0
        fps = 0

        while self.running:
            if self.paused:
                time.sleep(0.05)
                continue

            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            display = frame.copy()

            # Hand detection
            hands = self.detector.detect(frame)
            for hand in hands:
                bbox = hand["bbox"]
                x1, y1, x2, y2 = bbox
                color = (0, 255, 0) if hand["hand_label"] == "right" else (255, 0, 0)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

                landmarks = self.extractor.extract(frame, bbox)
                self.landmark_buffer.append(landmarks)

                for i in range(21):
                    lx = int((landmarks[i, 0] + 1) / 2 * (x2 - x1) + x1)
                    ly = int((landmarks[i, 1] + 1) / 2 * (y2 - y1) + y1)
                    cv2.circle(display, (lx, ly), 3, (0, 255, 255), -1)

            # Prediction
            result_info = {"text": "", "confidence": 0, "en": "", "zh": ""}
            if self.predictor and len(self.landmark_buffer) >= self.config["sequence"]["length"]:
                sequence = np.array(list(self.landmark_buffer))
                result = self.predictor.predict_single(sequence)
                if result:
                    self.current_result = result
                    self.result_time = time.time()
                    result_info = {
                        "text": self.translator.format_result(result),
                        "confidence": result["confidence"],
                        "en": result["en"],
                        "zh": result["zh"],
                    }

            # Display result on frame
            if self.current_result and (time.time() - self.result_time) < 3.0:
                text = self.translator.format_result(self.current_result)
                cv2.putText(display, text, (10, display.shape[0] - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

            # FPS
            fps_count += 1
            if time.time() - fps_time >= 1.0:
                fps = fps_count
                fps_count = 0
                fps_time = time.time()

            self.frame_ready.emit(display, result_info)
            self.fps_update.emit(fps)

        cap.release()

    def stop(self):
        self.running = False
        self.wait()


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("IS国际手语实时翻译系统")
        self.setMinimumSize(1200, 800)

        # Load config
        with open("config/config.yaml", "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        self.history = []
        self.recognition_thread = None

        self._setup_ui()
        self._setup_menu()
        self._setup_status_bar()

        # Auto-find model
        model_path = "checkpoints/best_model.pth"
        if not Path(model_path).exists():
            model_path = None
        self.model_path = model_path

    def _setup_ui(self):
        """Setup the main UI layout."""
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # Left: Video display
        left_panel = QVBoxLayout()

        self.video_label = QLabel()
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("background-color: #1a1a2e; border: 2px solid #16213e;")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setText("摄像头画面\n\n点击「开始识别」启动")
        self.video_label.setFont(QFont("Microsoft YaHei", 14))
        left_panel.addWidget(self.video_label)

        # Controls
        controls_layout = QHBoxLayout()

        self.start_btn = QPushButton("开始识别")
        self.start_btn.setStyleSheet("""
            QPushButton { background-color: #0f3460; color: white; padding: 10px 20px;
                         font-size: 14px; border-radius: 5px; }
            QPushButton:hover { background-color: #16213e; }
        """)
        self.start_btn.clicked.connect(self.toggle_recognition)
        controls_layout.addWidget(self.start_btn)

        self.pause_btn = QPushButton("暂停")
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self.toggle_pause)
        controls_layout.addWidget(self.pause_btn)

        self.speak_btn = QPushButton("语音播报")
        self.speak_btn.setEnabled(False)
        self.speak_btn.clicked.connect(self.speak_current)
        controls_layout.addWidget(self.speak_btn)

        left_panel.addLayout(controls_layout)

        # Confidence slider
        conf_layout = QHBoxLayout()
        conf_layout.addWidget(QLabel("置信度阈值:"))
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(50, 99)
        self.conf_slider.setValue(int(self.config["prediction"]["confidence_threshold"] * 100))
        self.conf_slider.valueChanged.connect(self.on_confidence_changed)
        conf_layout.addWidget(self.conf_slider)
        self.conf_label = QLabel(f"{self.conf_slider.value()}%")
        conf_layout.addWidget(self.conf_label)
        left_panel.addLayout(conf_layout)

        # Right: Results panel
        right_panel = QVBoxLayout()

        # Current result
        result_group = QGroupBox("识别结果")
        result_layout = QVBoxLayout()
        self.result_zh = QLabel("等待识别...")
        self.result_zh.setFont(QFont("Microsoft YaHei", 24, QFont.Weight.Bold))
        self.result_zh.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_zh.setStyleSheet("color: #e94560; padding: 10px;")
        result_layout.addWidget(self.result_zh)

        self.result_en = QLabel("")
        self.result_en.setFont(QFont("Microsoft YaHei", 12))
        self.result_en.setAlignment(Qt.AlignmentFlag.AlignCenter)
        result_layout.addWidget(self.result_en)

        self.result_conf = QLabel("")
        self.result_conf.setAlignment(Qt.AlignmentFlag.AlignCenter)
        result_layout.addWidget(self.result_conf)

        self.fps_label = QLabel("FPS: --")
        self.fps_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        result_layout.addWidget(self.fps_label)

        result_group.setLayout(result_layout)
        right_panel.addWidget(result_group)

        # TTS toggle
        self.tts_checkbox = QCheckBox("启用语音播报")
        self.tts_checkbox.setChecked(True)
        right_panel.addWidget(self.tts_checkbox)

        # History
        history_group = QGroupBox("识别历史")
        history_layout = QVBoxLayout()
        self.history_text = QTextEdit()
        self.history_text.setReadOnly(True)
        self.history_text.setMaximumHeight(300)
        history_layout.addWidget(self.history_text)

        clear_btn = QPushButton("清空历史")
        clear_btn.clicked.connect(self.clear_history)
        history_layout.addWidget(clear_btn)

        history_group.setLayout(history_layout)
        right_panel.addWidget(history_group)

        # Combine
        splitter = QSplitter(Qt.Orientation.Horizontal)
        left_widget = QWidget()
        left_widget.setLayout(left_panel)
        right_widget = QWidget()
        right_widget.setLayout(right_panel)

        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setSizes([700, 400])

        main_layout.addWidget(splitter)

    def _setup_menu(self):
        """Setup menu bar."""
        menubar = self.menuBar()

        file_menu = menubar.addMenu("文件")
        exit_action = QAction("退出", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        help_menu = menubar.addMenu("帮助")
        about_action = QAction("关于", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def _setup_status_bar(self):
        """Setup status bar."""
        self.statusBar().showMessage("就绪")

    def toggle_recognition(self):
        """Start or stop recognition."""
        if self.recognition_thread and self.recognition_thread.running:
            self.recognition_thread.stop()
            self.start_btn.setText("开始识别")
            self.pause_btn.setEnabled(False)
            self.speak_btn.setEnabled(False)
            self.statusBar().showMessage("已停止")
        else:
            self.recognition_thread = RecognitionThread(self.config, self.model_path)
            self.recognition_thread.frame_ready.connect(self.on_frame_ready)
            self.recognition_thread.fps_update.connect(self.on_fps_update)
            self.recognition_thread.start()
            self.start_btn.setText("停止识别")
            self.pause_btn.setEnabled(True)
            self.speak_btn.setEnabled(True)
            self.statusBar().showMessage("识别中...")

    def toggle_pause(self):
        """Pause or resume recognition."""
        if self.recognition_thread:
            self.recognition_thread.paused = not self.recognition_thread.paused
            self.pause_btn.setText("继续" if self.recognition_thread.paused else "暂停")

    def speak_current(self):
        """Speak the current result."""
        if self.recognition_thread and self.recognition_thread.current_result:
            zh = self.recognition_thread.current_result["zh"]
            self.recognition_thread.translator.speak(zh)

    def on_confidence_changed(self, value):
        """Handle confidence slider change."""
        self.conf_label.setText(f"{value}%")
        if self.recognition_thread:
            self.recognition_thread.set_confidence(value / 100.0)

    def on_frame_ready(self, frame: np.ndarray, result_info: dict):
        """Handle new frame from recognition thread."""
        # Convert frame to QPixmap
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        scaled = pixmap.scaled(self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio,
                               Qt.TransformationMode.SmoothTransformation)
        self.video_label.setPixmap(scaled)

        # Update result
        if result_info.get("zh"):
            self.result_zh.setText(result_info["zh"])
            self.result_en.setText(result_info["en"])
            self.result_conf.setText(f"置信度: {result_info['confidence']:.1%}")

            # Add to history
            timestamp = time.strftime("%H:%M:%S")
            entry = f"[{timestamp}] {result_info['zh']} ({result_info['en']}) {result_info['confidence']:.1%}"
            if not self.history or self.history[-1] != entry:
                self.history.append(entry)
                self.history_text.append(entry)

    def on_fps_update(self, fps: float):
        """Update FPS display."""
        self.fps_label.setText(f"FPS: {fps:.0f}")

    def clear_history(self):
        """Clear recognition history."""
        self.history.clear()
        self.history_text.clear()

    def show_about(self):
        """Show about dialog."""
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.about(self, "关于",
                          "IS国际手语实时翻译系统 v1.0\n\n"
                          "基于YOLOv11 + MediaPipe + 3D-CNN + Transformer\n"
                          "支持330类国际手语词汇识别\n\n"
                          "技术栈: PyTorch, PyQt6, Edge-TTS")

    def closeEvent(self, event):
        """Handle window close."""
        if self.recognition_thread:
            self.recognition_thread.stop()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # Dark theme
    from PyQt6.QtGui import QPalette, QColor
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.ColorRole.WindowText, Qt.GlobalColor.white)
    palette.setColor(QPalette.ColorRole.Base, QColor(35, 35, 35))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ColorRole.Text, Qt.GlobalColor.white)
    palette.setColor(QPalette.ColorRole.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ColorRole.ButtonText, Qt.GlobalColor.white)
    palette.setColor(QPalette.ColorRole.Highlight, QColor(142, 45, 197))
    app.setPalette(palette)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
