#!/bin/bash
set -eu
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
pip install 'diffusers>=0.32,<0.36' 'transformers>=4.48,<4.56' accelerate safetensors numpy scipy fastapi uvicorn pillow httpx 'opencv-python-headless>=4.12,<5'
python -c 'import torch; print(torch.xpu.get_device_name(0) if torch.xpu.is_available() else "No XPU detected")'
