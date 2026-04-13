# Edge Object Detection

A Python repository to compare and test different aspects of object detection on edge computing devices.

## Overview

This project benchmarks and evaluates object detection models for deployment on edge devices, covering:

- **Model comparison** — accuracy, latency, and throughput across architectures (YOLO, SSD, EfficientDet, etc.)
- **Quantization & optimization** — INT8, FP16, pruning, and knowledge distillation
- **Hardware profiling** — inference benchmarks on edge platforms (Jetson, Coral, RPi, etc.)
- **Memory & power analysis** — RAM footprint and energy consumption trade-offs

## Setup

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Project Structure

```
edge_object_detection/
├── data/               # Datasets (not tracked in git)
├── README.md
└── ...
```

## License

MIT
