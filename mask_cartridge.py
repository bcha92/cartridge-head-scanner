"""
Cartridge Case Head Scan Automated Segmentation & Masking Tool
--------------------------------------------------------------
Detects the primer cup boundary and segments key forensic regions on spent
cartridge case head scans (supporting both 8-bit optical photos and 16-bit
NBTRD depth/reflectance scans):
    1. Breech-face impression (Red)
    2. Aperture shear heuristic (Green)
    3. Firing pin shear rim (Purple)
    4. Firing pin impression (Light Blue)
    5. Firing pin drag / eccentricity vector (Arrow/Deep Blue)

Outputs side-by-side comparison images (Original vs. Masked) for review.

NOTICE: Please ensure reposity and virtual environment is set up properly (see README.md)
"""

# Modules Import

import argparse
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Supported Image Extensions

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Helper Functions (Scan and Segment)

def load_and_normalize(image_path: Path, target_size: int = 600) -> tuple[np.ndarray, np.ndarray]:
    """Load 8-bit or 16-bit scans (e.g., NBTRD PNGs) and resize proportionally."""
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Unable to read image: {image_path}")

    # Normalize 16-bit NBTRD depth/intensity maps to 8-bit [0, 255]
    if raw.dtype != np.uint8:
        raw = cv2.normalize(raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    if raw.ndim == 2:
        bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    elif raw.shape[2] == 4:
        bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    else:
        bgr = raw

    h, w = bgr.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    bgr_resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr_resized, cv2.COLOR_BGR2GRAY)
    return bgr_resized, gray


def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    """Apply CLAHE and median filtering to suppress specular glare while preserving striations."""
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    equalized = clahe.apply(gray)
    denoised = cv2.medianBlur(equalized, 5)
    return denoised


def detect_primer_circle(gray_eq: np.ndarray) -> tuple[int, int, int]:
    """
    Detect the outer circular primer pocket boundary using Hough Circle Transform.
    Tuned to target the full primer cup rather than the inner breech-face plateau.
    """
    h, w = gray_eq.shape
    min_dim = min(h, w)

    blurred = cv2.GaussianBlur(gray_eq, (9, 9), 2)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dim // 2,
        param1=90,
        param2=32,
        minRadius=int(min_dim * 0.33),
        maxRadius=int(min_dim * 0.48),
    )

    if circles is not None:
        circles = np.uint16(np.around(circles))
        img_cx, img_cy = w // 2, h // 2
        best = min(
            circles[0, :],
            key=lambda c: np.hypot(int(c[0]) - img_cx, int(c[1]) - img_cy),
        )
        return int(best[0]), int(best[1]), int(best[2])

    return w // 2, h // 2, int(min_dim * 0.40)


def segment_regions(gray_eq: np.ndarray, primer_circle: tuple[int, int, int]) -> dict[str, np.ndarray]:
    """
    Segment the primer interior into forensic sub-regions:
        - firing_pin_impression (Light Blue)
        - firing_pin_shear (Purple)
        - firing_pin_drag (Arrow Blue)
        - aperture_shear (Green)
        - breech_face (Red)
    """
    h, w = gray_eq.shape
    px, py, pr = primer_circle

    y_grid, x_grid = np.ogrid[:h, :w]
    dist_from_primer = np.sqrt((x_grid - px) ** 2 + (y_grid - py) ** 2)

    # Primer cup interior (inset slightly to exclude the dark primer-pocket gap)
    primer_interior = (dist_from_primer <= pr * 0.91).astype(np.uint8) * 255

    # Central search zone for the firing pin crater
    core_zone = (dist_from_primer <= pr * 0.52).astype(np.uint8) * 255
    core_pixels = gray_eq[core_zone > 0]

    # Isolate shadowed firing pin depression
    thresh_val = np.percentile(core_pixels, 30) if core_pixels.size > 0 else 80
    _, dark_mask = cv2.threshold(gray_eq, thresh_val, 255, cv2.THRESH_BINARY_INV)
    dark_mask = cv2.bitwise_and(dark_mask, core_zone)

    # Close ring-light specular highlights inside the dark firing pin crater
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, close_kernel)
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, open_kernel)

    # RETR_EXTERNAL + FILLED guarantees central ring-light glare is completely filled
    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    fp_impression = np.zeros((h, w), dtype=np.uint8)
    fp_drag = np.zeros((h, w), dtype=np.uint8)

    if contours:
        best_cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(best_cnt) > (np.pi * (pr * 0.12) ** 2):
            cv2.drawContours(fp_impression, [best_cnt], -1, 255, thickness=cv2.FILLED)

            # Separate directional firing pin drag if crater is elongated
            if len(best_cnt) >= 5:
                ellipse = cv2.fitEllipse(best_cnt)
                (ex, ey), (minor_axis, major_axis), _ = ellipse
                if major_axis > minor_axis * 1.25:
                    core_radius = int(minor_axis * 0.52)
                    fp_core_circle = np.zeros((h, w), dtype=np.uint8)
                    cv2.circle(fp_core_circle, (int(ex), int(ey)), core_radius, 255, -1)
                    fp_drag = cv2.subtract(fp_impression, fp_core_circle)
                    fp_impression = cv2.bitwise_and(fp_impression, fp_core_circle)
        else:
            cv2.circle(fp_impression, (px, py), int(pr * 0.26), 255, -1)
    else:
        cv2.circle(fp_impression, (px, py), int(pr * 0.26), 255, -1)

    # Firing pin shear: striated rim surrounding the firing pin impression
    shear_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    fp_combined = cv2.bitwise_or(fp_impression, fp_drag)
    fp_dilated = cv2.dilate(fp_combined, shear_kernel, iterations=1)
    fp_shear = cv2.subtract(fp_dilated, fp_combined)
    fp_shear = cv2.bitwise_and(fp_shear, primer_interior)

    # Aperture shear heuristic: high-gradient flow/shear lip along outer primer band
    sobelx = cv2.Sobel(gray_eq, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray_eq, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(sobelx, sobely)
    outer_ring = ((dist_from_primer >= pr * 0.72) & (dist_from_primer <= pr * 0.90)).astype(np.uint8) * 255
    ring_grads = grad_mag[outer_ring > 0]
    grad_thresh = np.percentile(ring_grads, 82) if ring_grads.size > 0 else 120
    aperture_shear = ((grad_mag >= grad_thresh) & (outer_ring > 0)).astype(np.uint8) * 255
    aperture_shear = cv2.morphologyEx(
        aperture_shear, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )

    # Breech-face impression (Red): remaining flattened primer plateau
    occupied = cv2.bitwise_or(fp_combined, fp_shear)
    occupied = cv2.bitwise_or(occupied, aperture_shear)
    breech_face = cv2.subtract(primer_interior, occupied)

    return {
        "breech_face": breech_face,
        "aperture_shear": aperture_shear,
        "firing_pin_shear": fp_shear,
        "firing_pin_impression": fp_impression,
        "firing_pin_drag": fp_drag,
    }


def render_overlay(bgr: np.ndarray, masks: dict[str, np.ndarray], alpha: float = 0.45) -> np.ndarray:
    """Blend color-coded forensic masks onto the original scan while preserving surface textures."""
    overlay = bgr.copy()

    color_map = {
        "breech_face": (0, 0, 230),             # 1. Red
        "aperture_shear": (40, 190, 40),        # 2. Green
        "firing_pin_shear": (180, 40, 180),     # 3. Purple
        "firing_pin_impression": (240, 190, 0), # 4. Light Blue
        "firing_pin_drag": (220, 40, 20),       # 5. Arrow/Deep Blue
    }

    any_mask = np.zeros(bgr.shape[:2], dtype=bool)
    for region, color in color_map.items():
        region_bool = masks[region] > 0
        overlay[region_bool] = color
        any_mask |= region_bool

    blended = bgr.copy()
    blended[any_mask] = cv2.addWeighted(bgr, 1.0 - alpha, overlay, alpha, 0)[any_mask]
    return blended

# Save results as images

def save_side_by_side(
    bgr_orig: np.ndarray,
    bgr_masked: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    """Save a publication-ready side-by-side comparison figure with a legend."""
    rgb_orig = cv2.cvtColor(bgr_orig, cv2.COLOR_BGR2RGB)
    rgb_masked = cv2.cvtColor(bgr_masked, cv2.COLOR_BGR2RGB)

    # Change "dpi" to change resolution/size of output_images
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), dpi=100)
    axes[0].imshow(rgb_orig)
    axes[0].set_title("Original Cartridge Head Scan", fontsize=12, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(rgb_masked)
    axes[1].set_title("Automated Segmentation Mask", fontsize=12, fontweight="bold")
    axes[1].axis("off")

    legend_patches = [
        mpatches.Patch(color=(0.90, 0.00, 0.00), label="1. Breech-Face Impression"),
        mpatches.Patch(color=(0.16, 0.75, 0.16), label="2. Aperture Shear"),
        mpatches.Patch(color=(0.71, 0.16, 0.71), label="3. Firing Pin Shear"),
        mpatches.Patch(color=(0.00, 0.75, 0.94), label="4. Firing Pin Impression"),
        mpatches.Patch(color=(0.08, 0.16, 0.86), label="5. Firing Pin Drag"),
    ]
    fig.legend(
        handles=legend_patches,
        loc="lower center",
        ncol=3,
        frameon=True,
        fontsize=9,
    )
    fig.suptitle(f"Cartridge Case Segmentation: {title}", fontsize=14, fontweight="bold", y=0.97)
    plt.tight_layout(rect=[0, 0.09, 1, 0.93])
    fig.savefig(output_path)
    plt.close(fig)


def process_directory(input_dir: Path, output_dir: Path) -> None:
    """Batch-process all cartridge scans in input_dir and write results to output_dir."""
    if not input_dir.exists():
        print(f"[ERROR] Input directory not found: {input_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    image_files = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_files:
        print(f"[INFO] No images found in '{input_dir}'. Add .jpg/.png cartridge scans and re-run.")
        return

    print(f"[INFO] Processing {len(image_files)} cartridge scan(s) from '{input_dir}'...")
    for img_path in image_files:
        bgr, gray = load_and_normalize(img_path)
        gray_eq = enhance_contrast(gray)
        primer_circle = detect_primer_circle(gray_eq)
        masks = segment_regions(gray_eq, primer_circle)
        masked_bgr = render_overlay(bgr, masks)

        out_file = output_dir / f"{img_path.stem}_masked.png"
        save_side_by_side(bgr, masked_bgr, out_file, title=img_path.name)
        print(f"  -> Saved: {out_file.name} (Primer center=({primer_circle[0]}, {primer_circle[1]}), r={primer_circle[2]}px)")

    print("[DONE] Batch processing complete.")


if __name__ == "__main__":
    # Anchored directly to the repository root where mask_cartridge.py resides
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Automated Cartridge Case Primer & Breech-Face Masking")
    parser.add_argument("--input", type=Path, default=repo_root / "input_images", help="Input directory of scans")
    parser.add_argument("--output", type=Path, default=repo_root / "output_images", help="Output directory for results")
    args = parser.parse_args()

    process_directory(args.input, args.output)
