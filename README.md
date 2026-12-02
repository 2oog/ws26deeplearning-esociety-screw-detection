# Motorcycle Bolt Tightness Detection

YOLO11n object detection pipeline to classify motorcycle bolts into `loose`, `slack`, and `tight`.

## Setup

**Windows (PowerShell 5.1):**
```powershell
.\setup.ps1
.\.venv-yolo\Scripts\Activate.ps1
```

**Linux:**
```bash
bash setup.sh
source .venv-yolo/bin/activate
```

## Pipeline

1. **Compress raw photos** (`images/raw` → `images/compressed`, `960×1280` / `1280×960` @ 95% JPEG):
   ```powershell
   python scripts/compress_images.py
   ```
2. **Seed labeling & auto-label** (train on `datasets/seed` and draft-label `images/compressed`):
   ```powershell
   python scripts/train_and_autolabel.py
   ```
3. **Review in Label Studio** (optional local CORS server + import JSON):
   ```powershell
   python scripts/yolo_to_labelstudio.py
   python scripts/serve_images.py
   ```
4. **Train final model** (80/20 split of `datasets/all` → `datasets/split`, 100 epochs):
   ```powershell
   python scripts/train_final.py
   ```
5. **Render predictions** (`images/compressed` → `images/rendered` with 3px outlines):
   ```powershell
   python scripts/render_predictions.py
   ```
