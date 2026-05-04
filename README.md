# SAM Object Removal

An interactive computer vision tool that combines **Meta's Segment Anything Model (SAM)** with OpenCV inpainting to detect and remove objects from images. Supports both AI-powered automatic segmentation and manual mask drawing modes.

---

## Features

- **AI Segmentation (SAM)** — Point-click to segment any object using Meta's ViT-H SAM model
- **Manual Mask Drawing** — Interactive OpenCV UI to draw masks by hand with adjustable brush size
- **Object Removal via Inpainting** — Removes segmented objects using OpenCV's Telea inpainting algorithm
- **Multi-mask Output** — SAM generates multiple candidate masks, automatically selects the best by confidence score
- **Brush Controls** — Increase/decrease brush size, toggle between draw and erase modes
- **GPU Accelerated** — Runs SAM on CUDA for fast inference

---

## Tech Stack

| Layer | Technology |
|---|---|
| AI Segmentation | Meta Segment Anything Model (SAM ViT-H) |
| Computer Vision | OpenCV |
| Deep Learning | PyTorch (CUDA) |
| Image Processing | Pillow, NumPy |
| Inpainting | OpenCV Telea Algorithm |

---

## Project Structure

```
sam-object-removal/
│
├── main.py             # Interactive manual mask drawing tool (OpenCV UI)
├── dl_sam.py           # SAM-powered automatic segmentation + inpainting
│
├── samples/            # Place your input images here
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/SyedWasifAli2136/sam-object-removal.git
cd sam-object-removal
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** PyTorch with CUDA support must be installed separately based on your CUDA version.
> Visit [pytorch.org](https://pytorch.org/get-started/locally/) to get the right command, e.g.:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
> ```

### 4. Download the SAM model checkpoint

Download the ViT-H checkpoint (~2.4GB) from Meta:

```bash
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

Or download manually from the [SAM GitHub releases](https://github.com/facebookresearch/segment-anything#model-checkpoints).

Place `sam_vit_h_4b8939.pth` in the project root.

---

## Usage

### Mode 1 — Manual Mask Drawing

Draw a mask manually over the object you want to remove, then apply inpainting.

```bash
python main.py
```

**Controls:**

| Key | Action |
|---|---|
| Mouse drag | Draw mask |
| `w` | Switch to draw mode (white) |
| `e` | Switch to erase mode |
| `=` | Increase brush size |
| `-` | Decrease brush size |
| `s` | Save mask and exit |
| `q` | Quit without saving |

The mask is saved as `output_mask.png`.

> To use a different image, update this line in `main.py`:
> ```python
> mask_creator.load_image('samples/your_image.jpg')
> ```

---

### Mode 2 — SAM Automatic Segmentation + Removal

Point at an object and let SAM segment and remove it automatically.

```python
from dl_sam import segment_and_remove_objects
import cv2

result = segment_and_remove_objects("samples/your_image.jpg")
cv2.imwrite("output_removed.png", result)
```

> To change the target object coordinates, update this line in `dl_sam.py`:
> ```python
> input_point = np.array([[x, y]])  # pixel coordinates of the object
> ```

---

## Pipeline Flow

```
Input Image
     │
     ├──── Manual Mode ────▶ OpenCV Drawing UI
     │                              │
     │                         Draw mask over object
     │                              │
     └──── SAM Mode ──────▶ Point coordinates
                                    │
                             SAM predicts masks
                                    │
                          Select best mask (highest score)
                                    │
                          OpenCV Telea Inpainting
                                    │
                            Output: Object Removed
```

---

## Requirements

- Python 3.9+
- CUDA-compatible GPU (recommended for SAM inference)
- ~2.4 GB disk space for SAM ViT-H checkpoint

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built by [Syed Wasif Ali](https://github.com/SyedWasifAli2136) · AI Engineer*
