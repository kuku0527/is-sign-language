"""Translation and TTS for sign language recognition results."""

import asyncio
import json
from pathlib import Path

import edge_tts


class Translator:
    """Translate IS sign IDs to Chinese text and provide TTS."""

    def __init__(self, vocab_path: str = "data/vocab.json", voice: str = "zh-CN-XiaoxiaoNeural",
                 rate: str = "+0%", volume: str = "+0%"):
        self.voice = voice
        self.rate = rate
        self.volume = volume

        with open(vocab_path, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)["vocab"]

    def translate(self, class_id: int) -> dict:
        """Get translation for a class ID."""
        info = self.vocab.get(str(class_id), {"en": "unknown", "zh": "未知"})
        return {
            "class_id": class_id,
            "en": info["en"],
            "zh": info["zh"],
        }

    async def _speak_async(self, text: str, output_path: str = None):
        """Generate speech asynchronously."""
        if output_path is None:
            output_path = "_tts_temp.mp3"
        communicate = edge_tts.Communicate(text, self.voice, rate=self.rate, volume=self.volume)
        await communicate.save(output_path)
        return output_path

    def speak(self, text: str, output_path: str = None) -> str:
        """Generate TTS audio for text (blocking)."""
        return asyncio.run(self._speak_async(text, output_path))

    def translate_and_speak(self, class_id: int, output_path: str = None) -> dict:
        """Translate and generate TTS."""
        info = self.translate(class_id)
        audio_path = self.speak(info["zh"], output_path)
        info["audio_path"] = audio_path
        return info

    def format_result(self, result: dict) -> str:
        """Format a prediction result as display text."""
        return f"{result['zh']} ({result['en']}) [{result['confidence']:.1%}]"
