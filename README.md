# Learning What Matters First: Sequential Adaptation of Time Series Foundation Models for Robust Financial Forecasting

**Fatemeh Chitsaz, Saman Heratizadeh** · School of Intelligent Systems, University of Tehran
*1st ICML Workshop on Foundation Models for Structured Data, Vancouver, 2025*

📄 Paper: [OpenReview](https://openreview.net/forum?id=HnUjWA1RCs) ([PDF copy](results/paper.pdf)) · 🏛️ [ICML 2025 poster page](https://icml.cc/virtual/2025/47515) · 🖼️ [Poster (PDF)](results/poster.pdf) · 🤗 Weights: [fatemeh-chitsaz/learning-what-matters-first](https://huggingface.co/fatemeh-chitsaz/learning-what-matters-first)

Fine-tuning **TimesFM** on stock prices gives a trade-off: better on the training stocks, worse on
**unseen stocks**. We look *inside* fine-tuning and measure how much each module's updates move it
toward its final fine-tuned weights:

$$\mathrm{NTP}^\ell_t = \frac{\Delta^\ell_t \cdot \mathrm{GAV}^\ell}{\lVert \mathrm{GAV}^\ell \rVert^2},\qquad
\Delta^\ell_t=\theta^\ell_t-\theta^\ell_{t-1},\quad \mathrm{GAV}^\ell=\theta^\ell_T-\theta^\ell_0$$

<p align="center"><img src="assets/ntp.png" width="520" alt="Normalized Tuning Progress"></p>

| Module | Mean NTP (before target epoch) |
|---|---:|
| Frequency embedding | **0.356** |
| Input projection | 0.261 |
| Transformer stack | 0.253 |
| Horizon projection | 0.248 |

<p align="center"><img src="assets/ntp_per_epoch.png" width="760" alt="NTP contribution per epoch"></p>

**Finding:** the early modules drive useful adaptation, while late modules mostly move *after* the best
epoch, i.e. they fit noise. **Method:** fine-tune **one module at a time**, in this data-driven order:

```
freq_emb → input_ff → transformer 0 → 1 → … → 19 → horizon_ff
```

Each phase trains only its module, keeps going while the validation loss beats the best value so far
(over all phases), and stops after 5 bad epochs. Fewer parameters train at once, so there is less drift and overfitting.

<p align="center"><img src="assets/sequential.png" width="820" alt="Sequential layer-wise fine-tuning"></p>

## Results

MSE in price space, averaged over stocks and 5 runs. **ID**: S&P 100 (test 2023-2024).
**OOD**: 100 other S&P 500 stocks never seen in training.

| Method | ID MSE ↓ | OOD MSE ↓ |
|---|---:|---:|
| **Sequential (ours)** | 31.98 | **20.67** |
| Input-First Gradual Unfreezing | 32.48 | 20.74 |
| Full fine-tuning | 32.83 | 20.79 |
| LoRA (rank 8) | **31.68** | 20.97 |
| Residual-only | 33.04 | 21.02 |
| BitFit | 32.67 | 21.04 |
| LayerNorm tuning | 32.58 | 21.05 |
| Gradual Unfreezing (ULMFiT) | 35.27 | 22.08 |
| Zero-shot TimesFM | 39.76 | 24.12 |

<p align="center"><img src="assets/results.png" width="820" alt="ID and OOD results"></p>

Starting from the **input side** matters: Input-First GU is much better than standard (output-first) GU,
and tuning one module at a time is better still.

## Released weights (🤗 Hugging Face)

| Folder | Content | ID MSE | OOD MSE |
|---|---|---:|---:|
| `sequential/` | Best checkpoint of the sequential run (validation stopped improving after transformer block 2) | 31.98 | 20.67 |

```bash
huggingface-cli download fatemeh-chitsaz/learning-what-matters-first --local-dir weights
```

The full fine-tuning and LoRA baselines are in [fatemeh-chitsaz/dual-adaptation-tsfm](https://huggingface.co/fatemeh-chitsaz/dual-adaptation-tsfm).

## Code

```
src/learning_what_matters/
  sequential.py      # ★ plans (sequential / gu / if_gu / adaptive), discriminative LR, phase loop
  weight_analysis.py # ★ Normalized Tuning Progress (NTP) and weight-change statistics
  config.py, data.py, training.py, evaluation.py, strategies.py, pipeline.py, adapters/
scripts/
  download_data.py   # daily close prices from Yahoo Finance
  analyze_ntp.py     # full fine-tuning with per-epoch checkpoints -> NTP per module
  train_sequential.py --plan sequential|if_gu|gu|adaptive
  train_baseline.py  --method full|lora|bitfit|layernorm|residual_only
```

### Quick start

```bash
pip install -r requirements.txt && pip install -e .     # Linux + NVIDIA GPU (JAX)
python scripts/download_data.py --out data/sp500.csv
python scripts/analyze_ntp.py                      # 1) which modules matter first?
python scripts/train_sequential.py --plan sequential   # 2) our method
python scripts/train_sequential.py --plan if_gu        #    Input-First Gradual Unfreezing
python scripts/train_sequential.py --plan gu           #    Gradual Unfreezing
python scripts/train_baseline.py --method lora         #    other baselines
```

A long sequential run can be resumed with `--start-phase K --best-eval-loss L`.

### Setup used in the paper

* Backbone `google/timesfm-1.0-200m` (JAX), context 64 trading days, next-day forecast.
* Train 2000-2021, validation 2022, test 2023-2024; per-stock standard scaling on the training period.
* Adam, cosine LR 1e-3 → 1e-4, early stopping with patience 5, loss = MSE of the median head.
* Gradual Unfreezing baselines follow ULMFiT: slanted triangular LR (max 0.01) and LR ÷2.6 per module.

## Other experiments

* **Adaptive order**: horizon block third instead of last: `python scripts/train_sequential.py --plan adaptive`.
* **Cumulative unfreezing with decaying layer LR** (×0.8 per layer).
* **Dual Adaptation**, a frozen-backbone alternative: [dual-adaptation-tsfm](https://github.com/fatemeh-chitsaz/dual-adaptation-tsfm).
* Weekly research log of the thesis: [androidwoman/stock-prediction](https://github.com/androidwoman/stock-prediction).

## Citation

```bibtex
@inproceedings{chitsaz2025learning,
  title     = {Learning What Matters First: Sequential Adaptation of Time Series Foundation Models for Robust Financial Forecasting},
  author    = {Chitsaz, Fatemeh and Heratizadeh, Saman},
  booktitle = {1st ICML Workshop on Foundation Models for Structured Data},
  year      = {2025}
}
```

## License

Apache-2.0. TimesFM and the vendored LoRA/DoRA code are © Google LLC (Apache-2.0).
