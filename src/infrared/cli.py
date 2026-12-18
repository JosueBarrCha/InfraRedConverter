import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from .pipeline import grayscale_baseline


def main():
    parser = argparse.ArgumentParser(description="Visible grayscale baseline (not NIR)")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve() or args.output.exists():
        parser.error("Output must be a new file")
    with Image.open(args.input) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB")) / 255.0
    result = grayscale_baseline(rgb)
    Image.fromarray(np.rint(result * 255).astype(np.uint8)).save(args.output)
    print("Saved visible grayscale baseline (not NIR):", args.output)


if __name__ == "__main__":
    main()
