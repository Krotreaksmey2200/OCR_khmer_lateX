"""
Fine-tune OCR Model on a new HuggingFace dataset.
Usage:
    python finetune_ocr.py --dataset krotreaksmey/khmer_math --checkpoint best_model.pt
    python finetune_ocr.py --dataset my-org/my-dataset --checkpoint best_model.pt --epochs 5 --lr 5e-4
    python finetune_ocr.py --dataset my-org/my-dataset --checkpoint best_model.pt --unfreeze-encoder
"""

import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from dataclasses import dataclass
from typing import Sequence
from torchvision.transforms import v2 as transforms
from datasets import load_dataset
import jiwer


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
class CharTokenizer:
    def __init__(self, chars, special_tokens=['<s>', '</s>', '<pad>', '<unk>']):
        self.special_tokens = special_tokens
        self.vocab = tuple(special_tokens[:1]) + tuple(chars) + tuple(special_tokens[1:])
        self.str_to_int = {s: i for i, s in enumerate(self.vocab)}
        self.int_to_str = {i: s for i, s in enumerate(self.vocab)}
        self.bos_id = self.str_to_int['<s>']
        self.eos_id = self.str_to_int['</s>']
        self.pad_id = self.str_to_int['<pad>']
        self.unk_id = self.str_to_int['<unk>']

    def __len__(self):
        return len(self.vocab)

    def encode(self, text, add_special_tokens=False):
        tokens = []
        i = 0
        while i < len(text):
            matched_special = False
            for spec in self.special_tokens:
                if text.startswith(spec, i):
                    tokens.append(self.str_to_int[spec])
                    i += len(spec)
                    matched_special = True
                    break
            if not matched_special:
                char = text[i]
                tokens.append(self.str_to_int.get(char, self.str_to_int['<unk>']))
                i += 1
        if add_special_tokens:
            tokens = [self.str_to_int['<s>']] + tokens + [self.str_to_int['</s>']]
        return tokens

    def decode(self, ids, ignore_special_tokens=False):
        if ignore_special_tokens:
            return "".join([self.int_to_str[i] for i in ids if self.int_to_str[i] not in self.special_tokens])
        return "".join([self.int_to_str.get(i, '<unk>') for i in ids])


def build_tokenizer():
    kh_charset = "០១២៣៤៥៦៧៨៩កខគឃងចឆជឈញដឋឌឍណតថទធនបផពភមយរលវសហឡអឥឧឳឪឱឫឬឭឮឦឰឯាិីឹឺុូួើឿៀេែៃោៅំះៈ់៉៊៍័៏៌្ ។៕៖ៗ"
    en_charset = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
    latex_charset = "/\\^_{}()+-=<>[]|!@#%&*~;:"
    return CharTokenizer(en_charset + kh_charset + latex_charset)


# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------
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
    def __init__(self, config, tokenizer):
        super().__init__()
        self.config = config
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
        for i in range(max_new_tokens):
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


# ---------------------------------------------------------------------------
# Dataset & transforms
# ---------------------------------------------------------------------------
def get_train_transform():
    return transforms.Compose([
        transforms.Resize((32, 128)),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_valid_transform():
    return transforms.Compose([
        transforms.Resize((32, 128)),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class KmDataset(torch.utils.data.Dataset):
    def __init__(self, tokenizer, ds, transform):
        super().__init__()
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
        batch = {
            "target_ids": tgt_tids,
            "input_ids": inp_tids,
            "img_tensor": torch.stack(imgs),
        }
        return batch


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate(model, valid_loader, device):
    total_loss = 0
    count = 0
    model.eval()
    with torch.inference_mode():
        for batch in valid_loader:
            imgs = batch['img_tensor'].to(device)
            input_tokens = batch['input_ids'].long().to(device)
            target_tokens = batch['target_ids'].long().to(device)
            _, loss = model(imgs, input_tokens, target_tokens)
            total_loss += loss.item()
            count += 1
    model.train()
    return total_loss / max(count, 1)


# ---------------------------------------------------------------------------
# Load pretrained model
# ---------------------------------------------------------------------------
def load_pretrained(checkpoint_path, tokenizer, device='cpu'):
    config = ModelConfig(
        img_size=(32, 128),
        patch_size=(4, 8),
        n_channel=3,
        vocab_size=len(tokenizer),
        block_size=64,
        n_layer=12,
        n_head=3,
        n_embed=192,
        dropout=0.1,
        bias=True,
    )
    model = OCRModel(config, tokenizer)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    return model, config


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Fine-tune Khmer + LaTeX OCR Model')
    parser.add_argument('--dataset', type=str, required=True, help='HuggingFace dataset name')
    parser.add_argument('--split', type=str, default='train', help='Dataset split for training')
    parser.add_argument('--val-split', type=str, default=None, help='Validation split (auto if None)')
    parser.add_argument('--checkpoint', type=str, required=True, help='Pretrained checkpoint path')
    parser.add_argument('--output', type=str, default='finetuned_model.pt', help='Output checkpoint path')
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=5e-4, help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size')
    parser.add_argument('--unfreeze-encoder', action='store_true', help='Unfreeze encoder for full fine-tuning')
    parser.add_argument('--val-ratio', type=float, default=0.1, help='Validation split ratio')
    parser.add_argument('--device', type=str, default='auto', help='Device (auto/cpu/cuda/mps)')
    args = parser.parse_args()

    if args.device == 'auto':
        if torch.cuda.is_available():
            device = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'
    else:
        device = args.device

    # Tokenizer
    tokenizer = build_tokenizer()
    print(f"Tokenizer vocab size: {len(tokenizer)}")

    # Load model
    print(f"Loading pretrained model from {args.checkpoint}...")
    model, config = load_pretrained(args.checkpoint, tokenizer, device)

    # Freeze/unfreeze encoder
    if args.unfreeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = True
        print("Encoder UNFROZEN (full fine-tuning)")
    else:
        for p in model.encoder.parameters():
            p.requires_grad = False
        print("Encoder FROZEN (decoder-only fine-tuning)")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable / 1e6:.2f}M / {total / 1e6:.2f}M")

    # Load dataset
    print(f"\nLoading dataset: {args.dataset}...")
    ds = load_dataset(args.dataset, split=args.split)

    # Split train/val
    if args.val_split:
        val_ds = load_dataset(args.dataset, split=args.val_split)
    else:
        split_result = ds.train_test_split(test_size=args.val_ratio, seed=168)
        ds = split_result['train']
        val_ds = split_result['test']

    print(f"Train samples: {len(ds)}, Val samples: {len(val_ds)}")

    train_dataset = KmDataset(tokenizer, ds, get_train_transform())
    val_dataset = KmDataset(tokenizer, val_ds, get_valid_transform())

    collator = DataCollatorWithPadding(tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collator)

    # Optimizer
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, betas=(0.9, 0.95),
    )
    from torch.optim.lr_scheduler import OneCycleLR
    grad_accum = 2
    max_steps = int(args.epochs * len(train_loader) / grad_accum)
    scheduler = OneCycleLR(optimizer, max_lr=args.lr, total_steps=max_steps, pct_start=0.1, anneal_strategy='cos', final_div_factor=20)
    scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda'))
    ctx = torch.amp.autocast(device_type=device, dtype=torch.bfloat16) if device == 'cuda' else nullcontext()

    # Training
    best_val_loss = float('inf')
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        optimizer.zero_grad(set_to_none=True)
        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        for batch_idx, batch in enumerate(train_loader):
            imgs = batch['img_tensor'].to(device)
            input_tokens = batch['input_ids'].long().to(device)
            target_tokens = batch['target_ids'].long().to(device)

            with ctx:
                _, loss = model(imgs, input_tokens, target_tokens)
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
                lrs = [g['lr'] for g in optimizer.param_groups]
                print(f"  Batch {batch_idx+1:4d}: Loss = {grad_accum * loss.item():.4f}, LR = {lrs[0]:.6f}")

        val_loss = validate(model, val_loader, device)
        print(f"  Epoch {epoch+1} Summary: Train Loss = {total_loss:.4f}, Val Loss = {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), args.output)
            print(f"  >> Saved best model (val_loss={val_loss:.4f})")

    # Final evaluation
    print(f"\n{'='*50}")
    print(f"Fine-tuning complete!")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Model saved to: {args.output}")
    print(f"{'='*50}")

    # Quick test on val set
    print(f"\nQuick test on validation set:")
    model.load_state_dict(torch.load(args.output, map_location=device, weights_only=True))
    model.eval()
    refs, preds = [], []
    for batch in val_loader:
        imgs = batch['img_tensor'].to(device)
        target_tokens = batch['target_ids'].long().to(device)
        for img, target in zip(imgs, target_tokens):
            pred_ids = model.generate(img, max_new_tokens=64, temperature=0.5)
            refs.append(tokenizer.decode(target.tolist(), ignore_special_tokens=True))
            preds.append(tokenizer.decode(pred_ids[0].tolist()[1:-1], ignore_special_tokens=True))
    cer = jiwer.cer(refs, preds)
    exact = sum(1 for r, p in zip(refs, preds) if r == p)
    print(f"  CER: {cer:.4f}")
    print(f"  Exact matches: {exact}/{len(refs)}")
    print(f"\nSample predictions:")
    for r, p in zip(refs[:10], preds[:10]):
        ok = '✓' if r == p else '✗'
        print(f"  {ok} Pred: {p:<40} Ref: {r}")


if __name__ == '__main__':
    from contextlib import nullcontext
    main()
