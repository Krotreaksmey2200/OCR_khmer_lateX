# Khmer + LaTeX OCR with PARSeq & BPE Tokenizer

An end-to-end OCR system for **Khmer script** and **LaTeX math expressions**, built on the [PARSeq](https://github.com/youdao-ai/PARSeq) vision transformer architecture with a custom BPE (Byte-Pair Encoding) tokenizer. Fine-tuned on the [`krotreaksmey/synthetic_khmer_math`](https://huggingface.co/datasets/krotreaksmey/synthetic_khmer_math) dataset using LoRA for parameter-efficient training.in hugging faec (`https://huggingface.co/krotreaksmey/TinyOCRkhmer`)

## Results

| Model | Exact Match | CER | Dataset |
|-------|------------|-----|---------|
| Base BPE OCR (12 epochs) | **97.5%** | **0.027** | `krotreaksmey/khmer_math` (8,962 samples) |
| LoRA Fine-tuned (10 epochs) | improving | — | `krotreaksmey/synthetic_khmer_math` (117K samples) |

## Architecture

```
Image (32x128 RGB)
  │
  ├─ Patch Embedding (4x8 patches) ──► 128 patches x 192-dim
  │
  ├─ PARSeq Encoder (12 Transformer blocks, frozen)
  │   └─ Position Embedding (128 x 192)
  │
  └─ Transformer Decoder (1 block, trainable)
      ├─ Token Embedding (BPE vocab 800 → 192)
      ├─ Causal Self-Attention (6 heads)
      ├─ Cross-Attention over encoder features
      ├─ Feed-Forward Network (192 → 768 → 192)
      └─ LM Head → 800 BPE tokens
```

**Total Parameters:** 6.31M (encoder 5.38M frozen + decoder 0.91M trainable)

## Project Structure

```
├── ocr_bpe_train.py              # Base model training (BPE tokenizer + PARSeq)
├── finetune_ocr.py               # LoRA fine-tuning script
├── test_ocr.py                   # CLI inference & evaluation
├── test_ocr_gui.py               # Tkinter GUI for interactive testing
│
├── BPE_OCR_ParSeq.ipynb          # Notebook: BPE tokenizer training & evaluation
├── Test_model.ipynb              # Notebook: batch testing with image display
├── fine_OCR.ipynb                # Notebook: LoRA fine-tuning (M3 optimized)
├── fine_OCR_Colab.ipynb          # Notebook: LoRA fine-tuning (Colab GPU optimized)
├── fine_OCR_fast.ipynb           # Notebook: LoRA with precomputed features (1.9x faster)
│
├── bpe_ocr_model.pt              # Trained base model weights
├── bpe_tokenizer_config.json     # BPE tokenizer vocabulary config
├── checkpoints_lora/             # LoRA training outputs
│   ├── best_lora.pt              # Best LoRA checkpoint
│   └── last_lora.pt              # Latest LoRA checkpoint
├── feature_cache/                # Precomputed encoder features
├── image/                        # Test images (11 samples)
└── test_results.json             # Evaluation results
```

## Quick Start

### Installation

```bash
pip install torch torchvision timm tokenizers datasets jiwer
```

### Train Base Model

```bash
python ocr_bpe_train.py --epochs 12 --lr 1e-3 --vocab-size 800
```

### Fine-tune with LoRA

```bash
# Colab GPU (recommended for large datasets)
# Open fine_OCR_Colab.ipynb and run all cells

# MacBook M3 (precomputed features for speed)
# Open fine_OCR_fast.ipynb and run all cells
```

### Test on Custom Images

```bash
# Single image
python test_ocr.py --images image/train_000010.jpg --checkpoint bpe_ocr_model.pt

# Batch from folder
python test_ocr.py --dir ./image/ --checkpoint bpe_ocr_model.pt

# Evaluate on HuggingFace dataset
python test_ocr.py --dataset krotreaksmey/khmer_math --split test --num-samples 100 --output results.json
```

### Interactive GUI

```bash
python test_ocr_gui.py
```

## BPE Tokenizer

The tokenizer uses a custom regex pattern `\\[a-zA-Z]+|.` to split LaTeX commands (e.g., `\frac`, `\sqrt`) as atomic units while handling individual characters otherwise.

```
Vocab size:  800 tokens
Pattern:     \\[a-zA-Z]+|.   (LaTeX commands + single chars)
Special:     <s> (BOS), </s> (EOS), <pad>, <unk>
```

**Key insight:** Splitting LaTeX commands as whole tokens (e.g., `\frac` = 1 token vs 5 tokens) reduces sequence length by ~3x and improves learning efficiency.

## LoRA Fine-tuning

Uses custom LoRA (Low-Rank Adaptation) targeting attention and FFN layers:

| Parameter | Value |
|-----------|-------|
| Rank | 8 |
| Alpha | 16 |
| Dropout | 0.05 |
| Targets | Q/K/V/O projections + FFN layers |
| Trainable params | 0.60M / 6.31M (9.5%) |
| Optimizer | AdamW (lr=5e-4, warmup 5%) |
| Scheduler | Cosine decay |

### Optimizations (fine_OCR_fast.ipynb)

- **Precomputed encoder features:** Encoder runs once, features cached as `.npy` files → 1.9x training speedup
- **Decoder-only training:** Skips encoder forward pass during training
- **Batch size 64:** 2x larger than standard (encoder cache enables this)
- **~45 min total** for 10 epochs on 117K samples (vs ~75 min without caching)

## Device Support

| Device | Training | Inference | Notes |
|--------|----------|-----------|-------|
| Apple M3 (MPS) | Yes | Yes | Primary dev platform, ~450 samples/s |
| NVIDIA CUDA | Yes | Yes | Recommended for large datasets |
| CPU | Yes | Yes | Slow, ~10-20 samples/s |
| Colab T4/A100 | Yes | Yes | Use `fine_OCR_Colab.ipynb` |

## Datasets

| Dataset | Samples | Description |
|---------|---------|-------------|
| `krotreaksmey/khmer_math` | 8,962 | Khmer math text images |
| `krotreaksmey/synthetic_khmer_math` | 146,914 | Synthetic Khmer math (train/val/test) |

## Citation

```bibtex
@article{PARSeq2022,
  title={PARSeq: Permuted Autoregressive Sequence Models for Scene Text Recognition},
  author={Li, Boshi and others},
  journal={arXiv preprint},
  year={2022}
}
```

## License

This project is for academic/research use. Model weights and datasets are subject to their original licenses.
