from setuptools import setup, find_packages

setup(
    name="is-sign-language",
    version="1.0.0",
    description="International Sign Language Recognition System",
    author="kuku0527",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "ultralytics>=8.0.0",
        "mediapipe>=0.10.0",
        "opencv-python>=4.8.0",
        "numpy>=1.24.0",
        "edge-tts>=6.1.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "scikit-learn>=1.3.0",
    ],
)
