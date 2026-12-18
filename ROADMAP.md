# Roadmap

- [x] Preserve Aerochrome in legacy; develop on main.
- [x] Establish package, CLI baseline, spectral API and CI configuration.
- [ ] v0.2: measured spectral library with provenance and licenses; validate numerical integration and camera response.
- [ ] v0.3: semantic segmentation, material probability mapping and uncertainty.
- [ ] v0.4: illumination, shadows, atmospheric radiance and native-resolution rendering.
- [ ] v0.5: calibrated 720/850 nm camera profiles, exposure, optional film effects, 16-bit export.
- [ ] v0.6: registered RGB/NIR benchmarks, independent splits, exposure alignment, compare grayscale and stronger baselines using MAE/SSIM and per-material errors.
- [ ] v0.8: bounded supervised residual refinement only if it improves held-out benchmarks.
- [ ] v1.0: GUI, batch processing, diagnostics and distribution.

Check dataset availability and licensing early, before committing to model training. No claim of physical accuracy without validation. Use feature branches for risky changes; main remains the integration branch.
