"""
Khmer + LaTeX OCR Model with BPE Tokenizer
============================================
Single-file training script that replaces the char-level tokenizer with BPE.

Usage:
    python ocr_bpe_train.py
    python ocr_bpe_train.py --epochs 10 --lr 1e-3
    python ocr_bpe_train.py --vocab-size 1000 --batch-size 8
    python ocr_bpe_train.py --device cuda --epochs 20

Requirements:
    pip install torch torchvision timm tokenizers datasets jiwer
"""

import os
import re
import json
import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from torchvision.transforms import v2 as transforms
from datasets import load_dataset

from tokenizers import Tokenizer, Regex
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Split
from tokenizers.processors import TemplateProcessing
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.normalizers import NFC

torch.manual_seed(168)


# =============================================================================
# BPE Tokenizer
# =============================================================================
class BPETokenizer:
    """BPE tokenizer wrapper with the same interface as CharTokenizer."""

    def __init__(self, hf_tokenizer):
        self._tok = hf_tokenizer
        self.bos_id = 0   # <s>
        self.eos_id = 1   # </s>
        self.pad_id = 2   # <pad>
        self.unk_id = 3   # <unk>

    def __len__(self):
        return self._tok.get_vocab_size()

    def encode(self, text, add_special_tokens=False):
        """Encode text to list of token IDs."""
        ids = list(self._tok.encode(text).ids)
        if add_special_tokens:
            return ids
        if ids and ids[0] == self.bos_id:
            ids = ids[1:]
        if ids and ids[-1] == self.eos_id:
            ids = ids[:-1]
        return ids

    def decode(self, ids, ignore_special_tokens=False):
        """Decode token IDs to text."""
        if ignore_special_tokens:
            ids = [i for i in ids if i not in (self.bos_id, self.eos_id, self.pad_id, self.unk_id)]
        return self._tok.decode(ids)

    def save(self, path):
        """Save tokenizer config for later re-training."""
        config = {
            'vocab_size': self._tok.get_vocab_size(),
            'pattern': r'\\[a-zA-Z]+|.',
            'min_frequency': 2,
        }
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)

    @classmethod
    def load(cls, config_path, data_path):
        """Load tokenizer by re-training from saved config + corpus data."""
        with open(config_path) as f:
            cfg = json.load(f)
        tok = train_bpe(data_path, cfg['vocab_size'])
        return cls(tok)


def train_bpe(data_path, vocab_size=800):
    """Train a BPE tokenizer from a text file (one line per sample)."""
    tok = Tokenizer(BPE(unk_token='<unk>'))
    tok.normalizer = NFC()
    tok.pre_tokenizer = Split(pattern=Regex(r'\\[a-zA-Z]+|.'), behavior='contiguous')
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=['<s>', '</s>', '<pad>', '<unk>'],
        min_frequency=2,
        show_progress=False,
    )
    tok.train([data_path], trainer)
    tok.post_processor = TemplateProcessing(
        single='<s> $A </s>',
        special_tokens=[('<s>', 0), ('</s>', 1), ('<pad>', 2), ('<unk>', 3)],
    )
    return tok


def prepare_corpus(dataset):
    """Clean dataset and save to temp file for BPE training."""
    texts = [d['text'].replace('\x0c', ' ').strip() for d in dataset]
    path = '/tmp/ocr_corpus.txt'
    with open(path, 'w', encoding='utf-8') as f:
        for t in texts:
            f.write(t + '\n')
    return path


# =============================================================================
# Model Components
# =============================================================================
class RMSNorm(nn.RMSNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)


class Linear(nn.Linear):
    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


@dataclass
class ModelConfig:
    img_size: Sequence[int]
    patch_size: Sequence[int]
    n_channel: int
    vocab_size: int
    block_size: int
    n_layer: int
    n_head: int
    n_embed: int
    dropout: float = 0.0
    bias: bool = True


class ImageEncoder(nn.Module):
    """ViT-based image encoder (PARSeq-tiny compatible)."""

    def __init__(self, config):
        from timm.models.vision_transformer import PatchEmbed, VisionTransformer
        super().__init__()
        vit = VisionTransformer(
            img_size=config.img_size,
            patch_size=config.patch_size,
            in_chans=config.n_channel,
            embed_dim=config.n_embed,
            depth=config.n_layer,
            num_heads=config.n_head,
            mlp_ratio=4,
            qkv_bias=True,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.0,
            embed_layer=PatchEmbed,
            num_classes=0,
        )
        # Remove CLS token (PARSeq weights expect no CLS)
        self.pos_embed = nn.Parameter(vit.pos_embed[:, 1:, :])
        self.patch_embed = vit.patch_embed
        self.blocks = vit.blocks
        self.norm = vit.norm
        del vit

    def forward(self, x):
        x = self.patch_embed(x)
        if self.pos_embed is not None:
            x = x + self.pos_embed
        for block in self.blocks:
            x = block(x)
        if self.norm is not None:
            x = self.norm(x)
        return x


class TextDecoder(nn.Module):
    """Transformer decoder with causal self-attention + cross-attention to encoder."""

    def __init__(self, config, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer
        self.n_head = 2 * config.n_head
        self.tok_embed = nn.Embedding(config.vocab_size, config.n_embed)
        self.pos_embed = nn.Parameter(torch.Tensor(1, config.block_size, config.n_embed))
        self.dropout = nn.Dropout(config.dropout)
        self.sa_ln = RMSNorm(config.n_embed)
        self.sa_attn = nn.MultiheadAttention(config.n_embed, self.n_head, dropout=config.dropout, batch_first=True)
        self.cross_ln = RMSNorm(config.n_embed)
        self.cross_attn = nn.MultiheadAttention(config.n_embed, self.n_head, dropout=config.dropout, batch_first=True)
        self.ffn_ln = RMSNorm(config.n_embed)
        dim_feedforward = 4 * config.n_embed
        self.ffn = nn.Sequential(
            Linear(config.n_embed, dim_feedforward, bias=config.bias),
            nn.GELU(),
            Linear(dim_feedforward, config.n_embed, bias=config.bias),
            nn.Dropout(config.dropout),
        )
        self.lm_head = Linear(config.n_embed, config.vocab_size)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x, xi, targets=None):
        b, t = x.size()
        tok_embed = self.tok_embed(x)
        query = self.dropout(tok_embed + self.pos_embed[:, :t])
        mask = torch.triu(torch.ones((t, t), dtype=torch.bool, device=x.device), 1)
        res = query
        query = self.sa_ln(res)
        query, _ = self.sa_attn(query, query, query, attn_mask=mask)
        res = res + query
        query, _ = self.cross_attn(self.cross_ln(res), xi, xi)
        res = res + query
        res = res + self.ffn(self.ffn_ln(res))
        if targets is not None:
            logits = self.lm_head(res).float()
            loss = F.cross_entropy(logits.flatten(end_dim=1), targets.flatten(), ignore_index=self.tokenizer.pad_id)
            return logits, loss
        else:
            return self.lm_head(res[:, [-1], :]).float(), _


class OCRModel(nn.Module):
    """Image Encoder + Text Decoder = OCR Model."""

    def __init__(self, config, tokenizer):
        super().__init__()
        self.tokenizer = tokenizer
        self.encoder = ImageEncoder(config)
        self.decoder = TextDecoder(config, tokenizer)

    def forward(self, img_tensor, input_tokens, targets_tokens=None):
        xi = self.encoder(img_tensor)
        logits, loss = self.decoder(input_tokens, xi, targets_tokens)
        return logits, loss

    @torch.inference_mode()
    def generate(self, img_tensor, max_new_tokens=64, temperature=1.0, top_k=None):
        xi = self.encoder(img_tensor.unsqueeze(0))
        idx = torch.full((xi.size(0), 1), fill_value=self.tokenizer.bos_id, dtype=torch.long, device=img_tensor.device)
        for _ in range(max_new_tokens):
            logits, _ = self.decoder(idx, xi)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            if idx_next.item() == self.tokenizer.eos_id:
                break
        return idx


# =============================================================================
# Dataset & Transforms
# =============================================================================
def get_transform():
    return transforms.Compose([
        transforms.Resize((32, 128)),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class KmDataset(torch.utils.data.Dataset):
    def __init__(self, tokenizer, ds, transform):
        self.tokenizer = tokenizer
        self.ds = ds
        self.transform = transform

    def __getitem__(self, index):
        data_point = self.ds[index]
        tok_ids = self.tokenizer.encode(data_point['text'], add_special_tokens=True)
        return {
            'img_tensor': self.transform(data_point['image']),
            'token_ids': tok_ids,
        }

    def __len__(self):
        return len(self.ds)


class DataCollatorWithPadding:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        imgs, inp_tids, tgt_tids = [], [], []
        for feature in features:
            imgs.append(feature['img_tensor'])
            inp_tids.append(torch.as_tensor(feature['token_ids'][:-1]))
            tgt_tids.append(torch.as_tensor(feature['token_ids'][1:]))
        tgt_tids = pad_sequence(tgt_tids, batch_first=True, padding_value=self.tokenizer.pad_id)
        inp_tids = pad_sequence(inp_tids, batch_first=True, padding_value=self.tokenizer.pad_id)
        return {
            'img_tensor': torch.stack(imgs),
            'input_ids': inp_tids,
            'target_ids': tgt_tids,
        }


# =============================================================================
# Training
# =============================================================================
def validate(model, loader, device, ctx):
    total_loss, count = 0, 0
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            imgs = batch['img_tensor'].to(device)
            inp = batch['input_ids'].long().to(device)
            tgt = batch['target_ids'].long().to(device)
            with ctx:
                _, loss = model(imgs, inp, tgt)
            total_loss += loss.item()
            count += 1
    model.train()
    return total_loss / max(count, 1)


def train(args):
    # --- Device ---
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    else:
        device = args.device

    use_amp = device == 'cuda'
    dtype = 'bfloat16' if use_amp and torch.cuda.is_bf16_supported() else ('float16' if use_amp else 'float32')
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
    ctx = torch.amp.autocast(device_type=device, dtype=ptdtype) if use_amp else nullcontext()
    scaler = torch.amp.GradScaler('cuda', enabled=(dtype == 'float16'))
    print(f"Device: {device} | Dtype: {dtype}")

    # --- Dataset ---
    print(f"\nLoading dataset: {args.dataset}...")
    ds = load_dataset(args.dataset, split=args.split)
    split_result = ds.train_test_split(test_size=args.val_ratio, seed=168)
    train_ds, val_ds = split_result['train'], split_result['test']
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    # --- BPE Tokenizer ---
    print("\nTraining BPE tokenizer...")
    corpus_path = prepare_corpus(ds)
    hf_tok = train_bpe(corpus_path, args.vocab_size)
    tokenizer = BPETokenizer(hf_tok)
    print(f"Vocab size: {len(tokenizer)}")

    transform = get_transform()
    train_dataset = KmDataset(tokenizer, train_ds, transform)
    val_dataset = KmDataset(tokenizer, val_ds, transform)
    collator = DataCollatorWithPadding(tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    # --- Model ---
    config = ModelConfig(
        img_size=(32, 128), patch_size=(4, 8), n_channel=3,
        vocab_size=len(tokenizer), block_size=64,
        n_layer=12, n_head=3, n_embed=192, dropout=0.1, bias=True,
    )
    model = OCRModel(config, tokenizer)

    # Load pretrained PARSeq-tiny encoder
    print("Loading PARSeq-tiny encoder weights...")
    m = torch.hub.load_state_dict_from_url(
        'https://github.com/baudm/parseq/releases/download/v1.0.0/parseq_tiny-e7a21b54.pt',
        map_location='cpu',
    )
    enc_state = {k.split('encoder.')[1]: v for k, v in m.items() if 'encoder' in k}
    model.encoder.load_state_dict(enc_state, strict=False)
    for p in model.encoder.parameters():
        p.requires_grad = False

    enc_p = sum(p.numel() for p in model.encoder.parameters()) / 1e6
    dec_p = sum(p.numel() for p in model.decoder.parameters() if p.requires_grad) / 1e6
    print(f"Encoder: {enc_p:.2f}M (frozen) | Decoder: {dec_p:.2f}M (trainable)")

    model = model.to(device)

    # --- Optimizer ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
    grad_accum = 2
    max_steps = int(args.epochs * len(train_loader) / grad_accum)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=max_steps,
        pct_start=0.1, anneal_strategy='cos', final_div_factor=20,
    )

    # --- Training Loop ---
    best_val_loss = float('inf')
    output_path = args.output

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        optimizer.zero_grad(set_to_none=True)
        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        for batch_idx, batch in enumerate(train_loader):
            imgs = batch['img_tensor'].to(device)
            inp = batch['input_ids'].long().to(device)
            tgt = batch['target_ids'].long().to(device)

            with ctx:
                _, loss = model(imgs, inp, tgt)
                loss = loss / grad_accum
                scaler.scale(loss).backward()

            if ((batch_idx + 1) % grad_accum == 0) or (batch_idx + 1 == len(train_loader)):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if (batch_idx + 1) % grad_accum == 0:
                    scheduler.step()

            total_loss += loss.item()
            if batch_idx % 180 == 0:
                lr = optimizer.param_groups[0]['lr']
                print(f"  Batch {batch_idx+1:4d}: Loss = {grad_accum * loss.item():.4f}, LR = {lr:.6f}")

        val_l = validate(model, val_loader, device, ctx)
        print(f"  Epoch {epoch+1}: Train Loss = {total_loss:.4f}, Val Loss = {val_l:.4f}")

        if val_l < best_val_loss:
            best_val_loss = val_l
            torch.save(model.state_dict(), output_path)
            print(f"  >> Saved best model (val_loss={val_l:.4f})")

    # --- Evaluation ---
    print(f"\n{'='*60}")
    print("Final Evaluation")
    print(f"{'='*60}")

    model.load_state_dict(torch.load(output_path, map_location=device, weights_only=True))
    model.eval()

    import jiwer
    refs, preds = [], []
    for batch in val_loader:
        imgs = batch['img_tensor'].to(device)
        tgt = batch['target_ids'].long().to(device)
        for img, target in zip(imgs, tgt):
            pred_ids = model.generate(img, max_new_tokens=64, temperature=0.001)
            refs.append(tokenizer.decode(target.tolist(), ignore_special_tokens=True))
            preds.append(tokenizer.decode(pred_ids[0].tolist()[1:-1], ignore_special_tokens=True))

    cer = jiwer.cer(refs, preds)
    exact = sum(1 for r, p in zip(refs, preds) if r == p)
    print(f"  Total samples:  {len(refs)}")
    print(f"  Exact matches:  {exact}/{len(refs)} ({100*exact/len(refs):.1f}%)")
    print(f"  CER:            {cer:.4f}")
    print(f"{'='*60}")

    # Show some predictions
    print(f"\n{'Prediction':<45} {'Reference':<45} OK")
    print('-' * 95)
    for r, p in zip(refs[:15], preds[:15]):
        ok = 'Y' if r == p else 'N'
        print(f"  {p:<43} {r:<43} {ok}")

    # Save tokenizer config
    tokenizer.save(args.tokenizer_config)
    print(f"\nTokenizer config saved to: {args.tokenizer_config}")
    print(f"Model saved to: {output_path}")


# =============================================================================
# Entry Point
# =============================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train OCR Model with BPE Tokenizer')
    parser.add_argument('--dataset', type=str, default='krotreaksmey/khmer_math', help='HuggingFace dataset')
    parser.add_argument('--split', type=str, default='train', help='Dataset split')
    parser.add_argument('--val-ratio', type=float, default=0.2, help='Validation split ratio')
    parser.add_argument('--output', type=str, default='bpe_ocr_model.pt', help='Output model path')
    parser.add_argument('--tokenizer-config', type=str, default='bpe_tokenizer_config.json', help='Tokenizer config path')
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=2e-3, help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size')
    parser.add_argument('--vocab-size', type=int, default=800, help='BPE vocab size')
    parser.add_argument('--device', type=str, default='auto', help='Device (auto/cpu/cuda/mps)')
    args = parser.parse_args()
    train(args)
