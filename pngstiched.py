from pathlib import Path
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # Helpful for large stitched mosaics

input_path = Path(
    "/home/hamburger/Documents/localization-pipeline-xautonomy/ortho_output/stitched_output/updated_mosaic.tif"
)
output_path = input_path.with_suffix(".png")

output_path.parent.mkdir(parents=True, exist_ok=True)

img = Image.open(input_path)

# Optional: convert 16-bit or float TIFFs to 8-bit before saving as PNG
if img.mode not in ("RGB", "RGBA", "L"):
  img = img.convert("RGB")

img.save(output_path)
print(f"Saved PNG to: {output_path}")