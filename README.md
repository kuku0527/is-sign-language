# IS Sign Language Recognition System

International Sign (IS/Gestuno) real-time recognition system with 330 vocabulary classes, Chinese translation, and voice synthesis.

## Features

- **Real-time Recognition**: Camera-based hand gesture detection at 30+ FPS
- **330 IS Vocabulary Classes**: Covers greetings, people, time, questions, actions, emotions, food, places, numbers, transport, medical, and common phrases
- **YOLOv11 Hand Detection**: Robust hand detection resistant to occlusion and lighting changes
- **MediaPipe 21-Point Landmarks**: Precise hand keypoint extraction
- **3D-CNN + Transformer**: Spatiotemporal feature extraction with temporal dependency modeling
- **Chinese Translation**: Real-time IS → Chinese text overlay
- **TTS Voice Synthesis**: Chinese voice output via Edge-TTS

## Architecture

```
Camera (720p)
    → YOLOv11 Hand Detection (bbox)
    → MediaPipe Hands (21 landmarks × 3 coords)
    → 3D-CNN + Transformer (330-class classification)
    → Chinese Translation + Edge-TTS Voice
```

## Installation

```bash
# Clone repository
git clone https://github.com/kuku0527/is-sign-language.git
cd is-sign-language

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Real-time Recognition

```bash
python app/realtime.py
```

Controls:
- `q`: Quit
- `s`: Speak current result

### 2. Data Collection

```bash
python scripts/collect_data.py
```

Controls:
- `0-9`: Select class by number
- `+/-`: Navigate classes
- `SPACE`: Start/stop recording
- `n`: Next class
- `q`: Quit

### 3. Preprocess Data

```bash
python scripts/preprocess.py
```

### 4. Train Model

```bash
python scripts/train.py
```

### 5. Evaluate Model

```bash
python scripts/evaluate.py
```

### 6. Run Tests

```bash
python tests/test_pipeline.py
```

## Project Structure

```
is-sign-language/
├── config/config.yaml          # Global configuration
├── data/
│   ├── vocab.json              # 330-class vocabulary mapping
│   ├── raw/                    # Raw video data
│   └── processed/              # Preprocessed landmark sequences
├── src/
│   ├── detection/              # YOLOv11 hand detection
│   ├── landmarks/              # MediaPipe landmark extraction
│   ├── model/                  # 3D-CNN + Transformer model
│   ├── translate/              # Translation + TTS
│   ├── data/                   # Dataset and augmentation
│   └── utils/                  # Utilities
├── scripts/                    # Data collection, training, evaluation
├── app/                        # Real-time application
├── tests/                      # Unit tests
└── docs/                       # Documentation
```

## Vocabulary Categories

| Category | Count | Examples |
|----------|-------|---------|
| Greetings | 20 | hello, thankyou, goodbye |
| People | 30 | I, you, friend, teacher |
| Time | 25 | today, tomorrow, week |
| Questions | 11 | what, where, when, why |
| Actions | 35 | eat, drink, walk, help |
| Emotions | 29 | happy, sad, love, like |
| Food & Items | 40 | water, rice, phone, book |
| Places | 21 | home, school, hospital |
| Numbers | 15 | zero, one, ten, hundred |
| Function Words | 19 | have, want, can, know |
| Transport | 15 | car, bus, train, plane |
| Medical | 15 | pain, fever, medicine |
| Phrases | 55 | Iloveyou, howareyou |

## Tech Stack

- **Python 3.10+**
- **PyTorch 2.x** - Deep learning framework
- **YOLOv11** (ultralytics) - Hand detection
- **MediaPipe** - Hand landmark extraction
- **Edge-TTS** - Chinese voice synthesis
- **OpenCV** - Camera and image processing

## License

MIT
