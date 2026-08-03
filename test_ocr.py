"""
Test OCR Model on custom images.
Usage:
    python test_ocr.py --images img1.png img2.jpg --checkpoint best_model.pt
    python test_ocr.py --dataset krotreaksmey/khmer_math --split test --num-samples 20
    python test_ocr.py --dir ./test_images/
"""

import argparse
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from dataclasses import dataclass
from typing import Sequence
from torchvision.transforms import v2 as transforms
from PIL import Image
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


# ---------------------------------------------------------------------------
# Build tokenizer (must match training)
# ---------------------------------------------------------------------------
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
# Image transform
# ---------------------------------------------------------------------------
def get_transform():
    return transforms.Compose([
        transforms.Resize((32, 128)),
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
def load_model(checkpoint_path, device='cpu'):
    tokenizer = build_tokenizer()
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
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# Predict single image
# ---------------------------------------------------------------------------
def predict_image(model, tokenizer, image_path_or_pil, device='cpu', temperature=0.5):
    transform = get_transform()
    if isinstance(image_path_or_pil, str):
        img = Image.open(image_path_or_pil).convert('RGB')
    else:
        img = image_path_or_pil.convert('RGB')
    img_tensor = transform(img).to(device)
    pred_ids = model.generate(img_tensor, max_new_tokens=64, temperature=temperature)
    pred_text = tokenizer.decode(pred_ids[0].tolist()[1:-1], ignore_special_tokens=True)
    return pred_text, img


# ---------------------------------------------------------------------------
# Evaluate on dataset
# ---------------------------------------------------------------------------
def evaluate_dataset(model, tokenizer, dataset, split='test', num_samples=None, device='cpu'):
    from datasets import load_dataset
    ds = load_dataset(dataset, split=split)
    if num_samples:
        ds = ds.select(range(min(num_samples, len(ds))))

    transform = get_transform()
    refs = []
    preds = []
    results = []

    for i, sample in enumerate(ds):
        img = sample['image'].convert('RGB')
        gt_text = sample['text']
        img_tensor = transform(img).to(device)
        pred_ids = model.generate(img_tensor, max_new_tokens=64, temperature=0.5)
        pred_text = tokenizer.decode(pred_ids[0].tolist()[1:-1], ignore_special_tokens=True)
        refs.append(gt_text)
        preds.append(pred_text)
        results.append({'index': i, 'ground_truth': gt_text, 'prediction': pred_text, 'match': gt_text == pred_text})

    cer_score = jiwer.cer(refs, preds)
    wer_score = jiwer.wer(refs, preds)

    return {
        'cer': cer_score,
        'wer': wer_score,
        'total_samples': len(refs),
        'exact_matches': sum(1 for r, p in zip(refs, preds) if r == p),
        'results': results,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Test Khmer + LaTeX OCR Model')
    parser.add_argument('--checkpoint', type=str, default='best_model.pt', help='Model checkpoint path')
    parser.add_argument('--images', nargs='+', help='List of image paths to test')
    parser.add_argument('--dir', type=str, help='Directory of images to test')
    parser.add_argument('--dataset', type=str, help='HuggingFace dataset name')
    parser.add_argument('--split', type=str, default='test', help='Dataset split')
    parser.add_argument('--num-samples', type=int, default=None, help='Number of samples to evaluate')
    parser.add_argument('--temperature', type=float, default=0.5, help='Generation temperature')
    parser.add_argument('--output', type=str, default=None, help='Save results to JSON file')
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

    print(f"Loading model from {args.checkpoint} on {device}...")
    model, tokenizer = load_model(args.checkpoint, device)
    print(f"Model loaded. Vocab size: {len(tokenizer)}")

    if args.dataset:
        # Evaluate on HF dataset
        print(f"\nEvaluating on {args.dataset} ({args.split})...")
        eval_result = evaluate_dataset(model, tokenizer, args.dataset, args.split, args.num_samples, device)
        print(f"\n{'='*50}")
        print(f"  Total samples:  {eval_result['total_samples']}")
        print(f"  Exact matches:  {eval_result['exact_matches']}")
        print(f"  CER:            {eval_result['cer']:.4f}")
        print(f"  WER:            {eval_result['wer']:.4f}")
        print(f"{'='*50}")
        print(f"\n{'Pred':<40} {'Refe':<40} {'OK'}")
        print('-' * 90)
        for r in eval_result['results'][:30]:
            ok = '✓' if r['match'] else '✗'
            pred_short = r['prediction'][:38]
            refe_short = r['ground_truth'][:38]
            print(f"  {pred_short:<38} {refe_short:<38} {ok}")
        if len(eval_result['results']) > 30:
            print(f"  ... and {len(eval_result['results']) - 30} more")
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(eval_result, f, indent=2, ensure_ascii=False)
            print(f"\nResults saved to {args.output}")

    elif args.images or args.dir:
        # Test on individual images
        image_paths = []
        if args.images:
            image_paths = args.images
        if args.dir:
            for fname in sorted(os.listdir(args.dir)):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    image_paths.append(os.path.join(args.dir, fname))

        if not image_paths:
            print("No images found!")
            return

        print(f"\nTesting on {len(image_paths)} image(s)...\n")
        all_results = []
        for img_path in image_paths:
            pred_text, img = predict_image(model, tokenizer, img_path, device, args.temperature)
            print(f"Image:   {img_path}")
            print(f"Predict: {pred_text}")
            print('-' * 60)
            all_results.append({'image': img_path, 'prediction': pred_text})

        if args.output:
            with open(args.output, 'w') as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)
            print(f"\nResults saved to {args.output}")
    else:
        print("Please specify --images, --dir, or --dataset")


if __name__ == '__main__':
    main()
