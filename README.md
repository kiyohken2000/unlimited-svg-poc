# unlimited-svg-poc

This repository checks whether Baidu's [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) runs locally on an Apple Silicon Mac (M1 Pro, 32GB) through llama.cpp, Metal and GGUF. Unlimited-SVG is a 3.34B MoE model that converts an image into an SVG. The repository also checks whether a local LLM can turn editing instructions into operations on the resulting SVG.

- **Results and conclusions:** `results/REPORT.md` (start with Chapter 1)
- **Decisions made during the work:** `docs/DECISIONS.md` (D1–D10)
- **Original plan:** `docs/HANDOFF_unlimited-svg-local-poc.md`
- **Test images:** `docs/TEST_IMAGES.md`
- **Blog post (Japanese):** `blog/unlimited-svg-local.md`

**Status (2026-12-02):** Verification is finished and building the app is on hold (see "使い所の検討と現時点の判断" in Chapter 8 of the report). Diagrams, logos and icons are practical. Photos are not.

## Setup

```sh
uv sync                                    # Python 3.12 + dependencies
brew install resvg                         # used to render SVGs
# llama.cpp: check out ce94c097b, apply the patch, then build (report Chapter 6)
# models: models/gguf/   = the Unlimited-SVG GGUFs converted for this project (D7)
#         models/editllm/ = the editing LLMs (Qwen3.5 / Gemma 4 / LFM3 / bge-m3-zeroshot)
```

Model weights, llama.cpp, generated outputs and the images the user provided are not committed (see `.gitignore`).

## Scripts

| Purpose | Command |
|---|---|
| Generate the synthetic test images | `uv run python scripts/make_synthetic_images.py` / `make_logo_images.py` |
| Preprocess (same steps as the official code, plus the Space's JPEG round trip) | `uv run python scripts/preprocess.py IMAGE --space-jpeg --out OUT.png` |
| Baseline output from the Hugging Face Space | `uv run python scripts/baseline_spaces.py IMAGE ...` |
| Convert locally (llama.cpp) | `uv run python scripts/run_llamacpp.py --quant Q5_K_M --images IMAGE ... [--sampler greedy\|dry16\|dry32\|auto]` |
| Recommended conversion (greedy → XML repair → DRY) | `uv run python scripts/run_llamacpp.py --quant Q5_K_M --sampler auto --images IMAGE` |
| Repair a broken SVG | `uv run python scripts/svg_repair.py IN.svg OUT.svg` |
| Score quality per quantization (SSIM, comparison images) | `uv run python scripts/evaluate.py` |
| Compare greedy and DRY | `uv run python scripts/eval_sampler.py --quant Q5_K_M --presets dry16 dry32` |
| Reduced-detail variants of the inputs | `uv run python scripts/make_detail_variants.py IMAGE ...` |
| SVG operations (ID normalization, summary, applying operations) | `uv run python scripts/svg_ops.py normalize\|summary\|apply ...` |
| Score editing instructions from a local LLM | `uv run python scripts/eval_edit.py --models Qwen3.5-4B-Q4_K_M` (`--rescore` scores the saved results again) |
| Route editing instructions with the classifier | `uv run python scripts/eval_router.py` |

## Main numbers (Q5_K_M, M1 Pro)

| Task | Result |
|---|---|
| Diagram or icon → SVG | About 18 s per image, peak memory 3.3GB, 6/6 succeeded |
| Photo or illustration → SVG | 4.5–9 minutes per image; 4/4 succeeded with `--sampler auto` |
| Editing instruction → operations (Qwen3.5-4B Q4_K_M) | 31/36 correct, median 2.2 s |
| Editing instruction → operations (Gemma 4 12B Q4_K_M) | 34/36 correct, median 5.2 s |
