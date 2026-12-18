# InfraRedConverter

Computational monochrome near-infrared photography simulator. RGB input cannot uniquely determine NIR reflectance; outputs are estimates, not measured infrared photographs.

## Foundation (0.1.0)

Python 3.11+, NumPy and Pillow. No neural model or external spectral data is required yet.

```sh
python -m pip install -e ".[dev]"
pytest
infrared input.jpg output.png
```

The CLI currently produces a **visible-light grayscale baseline**, not an infrared simulation. The spectral integration API is available for measured or explicitly synthetic curves. See ROADMAP.md. The original Aerochrome implementation is preserved in the legacy branch.
