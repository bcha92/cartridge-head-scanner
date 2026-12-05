# Cartridge Case Head Scan — Automated Segmentation & Masking

#### Personal Disclosure: This README.md including setup and virtual environment setup installations was written by me and edited with the assistance of AI for proofreading and grammar clarity for the average non-technical reader.

This is an automated computer-vision pipeline written in Python (`OpenCV` + `NumPy` + `Matplotlib`) to detect the primer cup and segment forensic regions on spent cartridge case head scans.

## 1. Methodology

1. **Scale Normalization (`load_and_normalize`)**: Input scans are proportionally resized to a standardized working resolution (`1200 x 600px` max dimension) so geometric thresholds generalize reliably across different image resolutions and cartridge calibers (e.g., 9mm Luger, .40 S&W, .45 ACP).
2. **Illumination & Glare Conditioning (`enhance_contrast`)**: Contrast Limited Adaptive Histogram Equalization (CLAHE) and median filtering suppress specular metallic glare while preserving fine breech-face toolmarks and striation edges.
3. **Primer Boundary Detection (`detect_primer_circle`)**: A tuned Hough Circle Transform locates the circular primer cup boundary, backed by a centered geometric prior fallback if lighting obscures the primer-pocket seam.
4. **Hierarchical Region Segmentation (`segment_regions`)**:
   - **Firing Pin Impression (Light Blue)**: Isolated inside the central primer core via adaptive percentile thresholding, morphological cleanup, and contour selection.
   - **Firing Pin Drag (Arrow/Deep Blue)**: Detected when the firing pin contour exhibits significant elliptical eccentricity (`major_axis > 1.25 * minor_axis`), separating the directional drag tail from the circular firing pin core.
   - **Firing Pin Shear (Purple)**: Extracted via morphological dilation around the firing pin crater rim.
   - **Aperture Shear (Green)**: Estimated via Sobel gradient magnitude thresholding along the outer primer perimeter band.
   - **Breech-Face Impression (Red)**: Computed as the remaining primer surface interior after subtracting the inner firing pin and shear masks.
5. **Semi-Transparent Overlay (`render_overlay`)**: Blends color-coded masks at 45% opacity so underlying forensic striation patterns remain visible for examiner verification.

## 2. Assumptions & Edge Cases

- **Framing Assumption**: Input scans are assumed to be roughly top-down (orthogonal) views of the cartridge case head with the primer reasonably centered.
- **Specular Glare & Shadows**: Deeply recessed firing pin craters or harsh side-lighting on brass/nickel primers can create false dark shadows; CLAHE and morphological opening mitigate small artifacts, though extreme oblique lighting may shift the firing pin boundary.
- **Multi-Scan / Batch Support**: Running the CLI script automatically batch-processes an entire directory of scans in `input_images/` and produces standardized side-by-side comparison figures in `output_images/`.

## 3. Setup & How to Run

### Prerequisites

- Python 3.10+

### Installation

```bash
# 1. Clone the repository
git clone https://github.com
cd cartridge-head-scanner

# 2. Create and activate a virtual environment
# Windows (PowerShell):
python -m venv .venv --copies
.\.venv\Scripts\Activate.ps1

# macOS / Linux:
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
python -m pip install -r requirements.txt
```

### Execution

1. (optional) Place sample cartridge case head images (`.jpg`, `.png`, `.tif`) inside the `input_images/` folder. I have provided 5 sample images courtesy of the US NBTRD database (https://tsapps.nist.gov/NRBTD/) of varying caliber sizes (3 of them are 9mm). You may also clear the `output_images/` folder if you prefer a clean scan (new execution will overwrite the previous images) or you may use your own case head scans in the `input_images/` folder.
2. Run the segmentation pipeline:

```bash
python mask_cartridge.py --input input_images --output output_images
```

3. Inspect the generated side-by-side comparison images in `output_images/`.
