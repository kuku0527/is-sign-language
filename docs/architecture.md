# IS Sign Language Recognition - Architecture

## System Overview

```
Camera (720p) → YOLOv11 Hand Detection → MediaPipe 21-Point Landmarks
    → 3D-CNN + Transformer Classifier → Chinese Translation + TTS
```

## Pipeline Stages

### 1. Hand Detection (YOLOv11)
- Model: YOLOv11n/s/m
- Input: 1280×720 camera frame
- Output: Hand bounding boxes with confidence ≥ 0.7
- Advantage: Occlusion-resistant, real-time (≥30 FPS)

### 2. Landmark Extraction (MediaPipe Hands)
- 21 key points per hand (x, y, z)
- Normalized to [-1, 1] range
- Sequence: 15 consecutive frames (~0.5 seconds)

### 3. Classification (3D-CNN + Transformer)
- Input: (15, 21, 3) landmark sequence
- 3D-CNN: Spatial-temporal feature extraction
- Transformer: Temporal dependency modeling
- Output: 330-class probability distribution (top-1, confidence ≥ 0.8)

### 4. Translation & TTS
- Chinese text overlay on video
- Edge-TTS Chinese voice synthesis
- Recognition log with timestamps

## Vocabulary (330 Classes)

| Category | Range | Count |
|----------|-------|-------|
| Greetings | 0-19 | 20 |
| People & Relations | 20-49 | 30 |
| Time & Frequency | 50-74 | 25 |
| Question Words | 75-85 | 11 |
| Daily Actions | 86-120 | 35 |
| Emotions & States | 121-149 | 29 |
| Food & Items | 150-189 | 40 |
| Places & Directions | 190-210 | 21 |
| Numbers | 211-225 | 15 |
| Function Words | 226-244 | 19 |
| Transport | 245-259 | 15 |
| Medical | 260-274 | 15 |
| Common Phrases | 275-329 | 55 |

## Dataset Sources

- WLASL: 2000 words, 21k samples
- ASL Citizen: 2731 words, 83k videos
- How2Sign: 16k words, 79 hours
- MS-ASL: 1000 words, 25k samples
