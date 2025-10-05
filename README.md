# Week 7 – Deliberately (and Proudly) Boring FFT Image Filtering

> Part of the ongoing **"Boring Project Series"**: incrementally building things that work, are stable, and refuse to be flashy.
>
> If you came for explosions or AI hallucinations… this ain't it. This week: frequency‑domain filtering done cleanly, predictably, and with just enough knobs to stay awake.

High‑quality (read: uneventful) frequency domain image filtering and visualization using:
* **FFTW** (2D complex DFT – it does math, we let it)
* **CImg** (minimal image container / IO – no drama)
* **Modern C++20** (RAII, spans, optionals; no template sorcery carnival)
* **GTest** (tests exist, they pass, move on)

---
## If You Only Have 30 Seconds
| Command                                                                   | Outcome                          |
|---------------------------------------------------------------------------|----------------------------------|
| `cmake -S cpp -B build-debug && cmake --build build-debug -j`             | Builds the thing                 |
| `ctest --test-dir build-debug`                                            | All green ✔                      |
| `./build-debug/fft_image_cimg --lp-radius 40 --hp-radius 12 --softness 6` | Generates filtered images        |
| Add `--save-raw`                                                          | Dumps extra diagnostic outputs   |
| Add `--benchmark 100`                                                     | Times FFT operations (no images) |

Benchmarks land in: `cpp/benchmarks/week7/`

---
## Features (Low Cholesterol Version)
| Feature               | Description                                                           |
|-----------------------|-----------------------------------------------------------------------|
| Forward / Inverse FFT | RAII wrappers; no leaks, no tears                                     |
| Low‑pass & High‑pass  | Circular, Gaussian, and Butterworth masks (DC at (0,0) – FFTW layout) |
| Soft Edges            | Linear falloff ring if you insist on smoothness                       |
| Visualization         | Shifted magnitude + shifted masks (only copies when needed)           |
| Raw Output Modes      | `--save-raw` for linear + signed mapped variants                      |
| Benchmark Mode        | `--benchmark N` for timing analysis                                   |
| Robust fftshift       | Works for **odd** sizes (unlike that one fragile tutorial)            |
| Negative Preservation | Sharpening doesn't nuke overshoot detail                              |
| Tests                 | Present, passing, calm                                                |

---
## Why So Boring?
Because boring means:
* No silent dimension bugs.
* No accidental double-shifts.
* No mystery normalization clipping half your edges.
* You can walk away from your keyboard *without* a creeping sense of unspecified chaos.

---
## Build
Prereqs: FFTW3, GTest, CMake (>=3.16), a C++20 compiler.
```bash
cmake -S cpp -B build-debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build-debug -j
ctest --test-dir build-debug --output-on-failure
```
Release:
```bash
cmake -S cpp -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j
```

---
## Run
Synthetic image (512×512 by default):
```bash
./build-debug/fft_image_cimg --lp-radius 40 --hp-radius 12 --softness 6
```
Gaussian low-pass + Butterworth high-pass:
```bash
./build-debug/fft_image_cimg --lp-gaussian 25 --hp-butter 15 --hp-butter-order 4 --save-raw
```
Benchmark mode (timing only, no image output):
```bash
./build-debug/fft_image_cimg --benchmark 100 --lp-butter 30 --hp-gaussian 8
```

### Parameters
| Flag                      | Meaning                                           | Default   |
|---------------------------|---------------------------------------------------|-----------|
| `--input <path>`          | External image (first channel only)               | synthetic |
| `--lp-radius <int>`       | Low‑pass circular cutoff radius                   | 50        |
| `--hp-radius <int>`       | High‑pass circular cutoff radius                  | 15        |
| `--softness <int>`        | Linear transition width (circular masks)          | 4         |
| `--lp-gaussian <float>`   | Low‑pass Gaussian sigma (overrides circular)      | -         |
| `--hp-gaussian <float>`   | High‑pass Gaussian sigma (overrides circular)     | -         |
| `--lp-butter <float>`     | Low‑pass Butterworth cutoff (overrides circular)  | -         |
| `--lp-butter-order <int>` | Butterworth order for low-pass                    | 2         |
| `--hp-butter <float>`     | High‑pass Butterworth cutoff (overrides circular) | -         |
| `--hp-butter-order <int>` | Butterworth order for high-pass                   | 2         |
| `--benchmark <int>`       | Run N timing iterations (no image output)         | -         |
| `--save-raw`              | Emit extra raw visualizations                     | off       |

### Output Directory
```
cpp/benchmarks/week7/
```
| File                     | What It Is                  |
|--------------------------|-----------------------------|
| `original_cimg.png`      | Source (real or synthetic)  |
| `spectrum_cimg.png`      | Shifted log magnitude       |
| `mask_lowpass_cimg.png`  | Shifted LP mask             |
| `mask_highpass_cimg.png` | Shifted HP mask             |
| `blur_cimg.png`          | Normalized low-pass result  |
| `sharpen_cimg.png`       | Normalized high-pass result |
| `*_raw_linear.png`       | Stretch min→0 max→255       |
| `*_raw_signed.png`       | 0 mapped to mid‑gray (128)  |

### Raw Mapping Logic (`--save-raw`)
| Variant | Formula               | Purpose                |
|---------|-----------------------|------------------------|
| Linear  | `(x - min)/(max-min)` | Full contrast spread   |
| Signed  | `x/(2*absMax) + 0.5`  | Preserve sign & center |

---
## Mask Generation Cliff Notes
**Circular** `make_frequency_mask(w,h,r,invert,s)`:
* DC at (0,0) (FFTW layout)
* Signed frequency coordinates via wrap (`x - width` when needed)
* `invert=false` → low‑pass, `invert=true` → high‑pass
* Softness > radius ⇒ radial gradient instead of ring

**Gaussian** `make_gaussian_frequency_mask(w,h,sigma,invert)`:
* Bell curve centered at DC (0,0)
* `exp(-d²/(2σ²))` profile
* Smooth transitions, no abrupt cutoff

**Butterworth** `make_butterworth_frequency_mask(w,h,cutoff,order,invert)`:
* `1/(1 + (D/D₀)^(2n))` profile
* Higher order → sharper transition
* Maximally flat passband

---
## Shift Strategy (No Double Shuffle)
* Filtering uses *unshifted* spectra.
* Only visualization copies get shifted.
* No “shift → mask → unshift → whoops shift again” tragedies.

---
## Negative Handling (High‑Pass)
1. Raw retained if requested.
2. If min < 0 → offset+scale.
3. Else pure scale.
4. Final `cut()` instead of blind normalize → no black plateaus.

---
## Tests
```bash
ctest --test-dir build-debug --output-on-failure
```
Suites:
* MaskTest – geometry & softness
* FFTTest – round trip sanity
* FilteringTest – variance behavior
* FFTShiftOddTest – odd + non-square safety

---
## Use Your Own Image
```bash
./build-debug/fft_image_cimg \
  --input path/to/image.png \
  --lp-radius 60 --hp-radius 10 --softness 8 --save-raw
```
Only channel 0 is used (grayscale). Multi-channel would just apply per component— left as an exercise for the sufficiently bored.

---
## Typical Workflow
```bash
cmake -S cpp -B build-debug
cmake --build build-debug -j
ctest --test-dir build-debug --output-on-failure
rm -f cpp/benchmarks/week7/*.png
./build-debug/fft_image_cimg --lp-radius 40 --hp-radius 12 --softness 6 --save-raw
```

---
## Repo Layout
```
cpp/
  fft_image_cimg.cpp        # Main driver
  core/mask_utils.h         # Spatial & frequency masks
  tests/                    # GTest units
  benchmarks/week7/         # Generated outputs
  CMakeLists.txt
```

---
## Boredom Break Ideas (Extensions)
| Idea                             | Effort  | Payoff                   | Status     |
|----------------------------------|---------|--------------------------|------------|
| ~~Gaussian / Butterworth masks~~ | ~~Low~~ | ~~Smoother transitions~~ | ✅ **Done** |
| Notch / band-stop pairs          | Medium  | Kill periodic noise      | Pending    |
| ~~Batch mode & timing~~          | ~~Low~~ | ~~Numbers for slides~~   | ✅ **Done** |
| Multi-channel filtering          | Medium  | Fancy color illusions    | Pending    |
| Phase-only reconstruction        | Medium  | Educational weirdness    | Pending    |
| SSE/AVX magnitude pass           | Medium  | Speed bragging rights    | Pending    |

---
## License
MIT – see `LICENSE`.

## Credits
* FFTW – http://www.fftw.org/
* CImg – https://cimg.eu/

---
Questions? Enhancements? Or just here to enjoy structured monotony— all valid.
