# IS Sign Language Recognition System

International Sign (IS/Gestuno) real-time recognition system — 330 vocabulary classes with Chinese translation and voice synthesis.

## Architecture

```
Camera (720p)
  → YOLOv11 Hand Detection (bbox)
  → MediaPipe Hands (21 landmarks × 3 coords)
  → 3D-CNN + Transformer (330-class classification)
  → Chinese Translation + Edge-TTS Voice
```

## Features

- **330 IS Vocabulary Classes**: Greetings, people, time, questions, actions, emotions, food, places, numbers, transport, medical, phrases
- **Real-time Recognition**: 15+ FPS (CPU), 30+ FPS (GPU)
- **YOLOv11 Hand Detection**: Occlusion-resistant, multi-hand support
- **MediaPipe 21-Point Landmarks**: Precise hand keypoint extraction
- **3D-CNN + Transformer**: Spatiotemporal feature extraction with temporal attention
- **PyQt6 Desktop GUI**: Dark theme, camera display, history, TTS controls
- **Flask Web App**: Browser-based recognition via WebSocket
- **AMP Training**: Mixed precision with gradient clipping and early stopping

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download & Prepare Dataset

```bash
# Download WLASL dataset and map to IS vocabulary
python scripts/download_dataset.py --synthetic-only

# For real video data (slow, requires internet):
python scripts/download_dataset.py --max-videos 20
```

### 3. Train Model

```bash
python scripts/train.py
```

Training uses AMP mixed precision, CosineAnnealing LR, early stopping, and TensorBoard logging.

### 4. Run Real-time Recognition

```bash
# OpenCV window
python app/realtime.py

# PyQt6 Desktop GUI
python app/gui_pyqt6.py

# Flask Web App (open http://localhost:5000)
python app/flask_web.py
```

### 5. Evaluate & Export

```bash
# Evaluate model
python scripts/evaluate.py

# Export to ONNX
python scripts/export_onnx.py --quantize
```

## Project Structure

```
is-sign-language/
├── config/config.yaml          # Global configuration
├── data/
│   ├── vocab.json              # 330-class vocabulary (EN/ZH)
│   ├── wlasl_v0.3.json         # WLASL annotations
│   ├── wlasl_is_mapping.json   # WLASL → IS mapping
│   ├── raw/                    # Raw video data
│   └── processed/              # Landmark sequences (.npy)
├── src/
│   ├── detection/              # YOLOv11 hand detection
│   ├── landmarks/              # MediaPipe landmark extraction
│   ├── model/                  # 3D-CNN + Transformer
│   ├── translate/              # Translation + TTS
│   ├── data/                   # Dataset + augmentation
│   └── utils/                  # Logging
├── scripts/
│   ├── download_dataset.py     # WLASL download + mapping
│   ├── preprocess.py           # Video → landmarks
│   ├── train.py                # Training entry point
│   ├── evaluate.py             # Model evaluation
│   └── export_onnx.py          # ONNX export + quantization
├── app/
│   ├── realtime.py             # OpenCV real-time app
│   ├── gui_pyqt6.py            # PyQt6 desktop GUI
│   └── flask_web.py            # Flask web application
├── templates/index.html        # Web UI
├── tests/test_pipeline.py      # Unit tests
└── docs/architecture.md        # Architecture docs
```

## Vocabulary (330 Classes)

| Category | Count | Examples |
|----------|-------|---------|
| Greetings | 20 | hello, thankyou, goodbye, please |
| People | 30 | I, you, friend, teacher, doctor |
| Time | 25 | today, tomorrow, week, month |
| Questions | 11 | what, where, when, why, how |
| Actions | 35 | eat, drink, walk, help, work |
| Emotions | 29 | happy, sad, love, like, good |
| Food & Items | 40 | water, rice, phone, book, money |
| Places | 21 | home, school, hospital, park |
| Numbers | 15 | zero, one, ten, hundred |
| Function Words | 19 | have, want, can, know, think |
| Transport | 15 | car, bus, train, plane |
| Medical | 15 | pain, fever, medicine, emergency |
| Phrases | 55 | Iloveyou, howareyou, Ineedhelp |

## Dataset

The system uses WLASL (Word-Level American Sign Language) mapped to IS vocabulary:
- **WLASL**: 2000 words, 21k+ videos from YouTube/ASL websites
- **Mapping**: All 330 IS classes matched to WLASL words via string similarity
- **Synthetic fallback**: Classes without real videos get procedural landmark data

## Tech Stack

- **Python 3.10+**
- **PyTorch 2.x** with CUDA/AMP
- **YOLOv11** (ultralytics) — hand detection
- **MediaPipe** — landmark extraction
- **Edge-TTS** — Chinese voice synthesis
- **PyQt6** — desktop GUI
- **Flask + SocketIO** — web application
- **TensorBoard** — training visualization

## Model

- **Parameters**: 2.7M
- **Input**: (B, 1, 15, 21, 3) — 15 frames × 21 landmarks × 3 coords
- **Output**: (B, 330) — class logits
- **Backbone**: 3× Conv3D blocks → Transformer Encoder (4 layers, 8 heads)

## License

MIT
