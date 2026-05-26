"""Tests for the IS sign language recognition pipeline."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_vocab_loading():
    """Test vocab.json is valid and contains 330 classes."""
    with open("data/vocab.json", "r", encoding="utf-8") as f:
        vocab_data = json.load(f)

    assert vocab_data["num_classes"] == 330
    assert len(vocab_data["vocab"]) == 330

    # Check structure
    for idx in range(330):
        entry = vocab_data["vocab"][str(idx)]
        assert "en" in entry
        assert "zh" in entry
        assert "category" in entry

    print("[PASS] Vocab loading test passed")


def test_augmentation():
    """Test data augmentation functions."""
    from src.data.augment import augment_sequence, random_rotation, random_scale

    landmarks = np.random.randn(15, 21, 3).astype(np.float32)

    # Test rotation
    rotated = random_rotation(landmarks)
    assert rotated.shape == landmarks.shape

    # Test scale
    scaled = random_scale(landmarks)
    assert scaled.shape == landmarks.shape

    # Test full augmentation
    augmented = augment_sequence(landmarks)
    assert augmented.shape == landmarks.shape

    print("[PASS] Augmentation test passed")


def test_model_forward():
    """Test model forward pass."""
    import torch
    from src.model.network import SignLanguageModel

    model = SignLanguageModel(num_classes=330, d_model=128, nhead=4,
                               num_encoder_layers=2, dim_feedforward=256)

    # Input: (B, 1, T, 21, 3)
    x = torch.randn(2, 1, 15, 21, 3)
    output = model(x)

    assert output.shape == (2, 330)
    print("[PASS] Model forward test passed")


def test_model_predictor():
    """Test predictor initialization and prediction."""
    import torch
    from src.model.network import SignLanguageModel

    # Create and save a dummy model
    model = SignLanguageModel(num_classes=330, d_model=128, nhead=4,
                               num_encoder_layers=2, dim_feedforward=256)
    checkpoint_path = "checkpoints/test_model.pth"
    Path("checkpoints").mkdir(exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, checkpoint_path)

    from src.model.predictor import Predictor
    predictor = Predictor(checkpoint_path)

    # Test prediction
    sequence = np.random.randn(15, 21, 3).astype(np.float32)
    results = predictor.predict(sequence)

    assert len(results) > 0
    assert "class_id" in results[0]
    assert "zh" in results[0]
    assert "confidence" in results[0]

    # Cleanup
    Path(checkpoint_path).unlink()

    print("[PASS] Predictor test passed")


def test_translator():
    """Test translator module."""
    from src.translate.translator import Translator

    translator = Translator()

    # Test translation
    result = translator.translate(0)
    assert result["zh"] == "你好"
    assert result["en"] == "hello"

    # Test format
    formatted = translator.format_result({
        "zh": "你好", "en": "hello", "confidence": 0.95
    })
    assert "你好" in formatted
    assert "hello" in formatted

    print("[PASS] Translator test passed")


def test_dataset():
    """Test dataset loading."""
    from src.data.dataset import ISSignDataset

    # Create dummy data
    data_dir = Path("data/processed/000")
    data_dir.mkdir(parents=True, exist_ok=True)
    dummy = np.random.randn(15, 21, 3).astype(np.float32)
    np.save(str(data_dir / "test_sample.npy"), dummy)

    dataset = ISSignDataset("data/processed")
    assert len(dataset) > 0

    tensor, label = dataset[0]
    assert tensor.shape == (1, 15, 21, 3)

    # Cleanup
    Path(data_dir / "test_sample.npy").unlink()

    print("[PASS] Dataset test passed")


def test_landmark_extractor():
    """Test landmark extractor initialization."""
    from src.landmarks.landmark_extractor import LandmarkExtractor

    extractor = LandmarkExtractor()
    assert extractor is not None

    # Test with a dummy image
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    landmarks = extractor.extract(dummy_frame)
    assert landmarks.shape == (21, 3)

    print("[PASS] Landmark extractor test passed")


def main():
    """Run all tests."""
    print("=" * 50)
    print("IS Sign Language Recognition - Test Suite")
    print("=" * 50)

    tests = [
        test_vocab_loading,
        test_augmentation,
        test_model_forward,
        test_model_predictor,
        test_translator,
        test_dataset,
        test_landmark_extractor,
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"[FAIL] {test.__name__}: {e}")
            failed += 1

    print("=" * 50)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 50)

    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
