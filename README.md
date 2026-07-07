# Pisces

**Purpose**: Estimate body composition metrics (BMI, body fat %, weight) from facial landmarks without requiring a scale. Built to explore whether facial morphometrics could serve as a non-invasive, accessible health indicator.

## Overview

Dual-model system that analyzes facial geometry to predict body metrics:
- **ViT Model**: Fine-tuned Vision Transformer for direct BMI prediction from images
- **Geometric Fallback**: Weighted facial measurements (jaw taper, cheek convexity, fWHR) as alternative when neural model unavailable

Detects 468 facial landmarks via MediaPipe, computes morphometric features across 8 regions, derives weight/fat estimates based on provided height.

## Quick Start

```bash
export WEIGHTS_PATH="/path/to/model.pt"
pip install fastapi uvicorn torch torchvision mediapipe pillow
uvicorn main:app --host 0.0.0.0 --port 8000
```

## API

**POST /predict**
```json
{
  "landmarks": [[x, y, z], ...],
  "height": 175,
  "image_base64": "...",
  "age": 25,
  "sex": "male"
}
```

Returns: `{bmi, weight_kg, confidence, measurements, status}`

## Architecture

- **Backend**: FastAPI + PyTorch inference
- **Frontend**: Vanilla JS with canvas particle effects, camera/upload UI
- **Models**: ViT-H (fine-tuned) or geometric morphometrics

## How It Works

**Geometric**: Combines 6 facial ratios (aspect ratio, fWHR, jaw taper, cheek convexity, nasal proportions, face thirds) weighted against population means. Baseline BMI 24.5 adjusted by deviations.

**ViT**: 518×518 normalized images → ViT-H → BMI output [13–55]. Empirically more accurate; confidence fixed at 85%.

## Limitations

- Estimates only; not clinically validated
- Affected by lighting, angle, camera distortion
- Requires near-frontal pose
- Doesn't distinguish muscle from fat

**Disclaimer**: For health metrics, consult a professional.

## Tech

- Python 3.9+, PyTorch, MediaPipe, FastAPI
- HTML/CSS/JS frontend, Canvas-based UI
- Optional: CUDA GPU support
