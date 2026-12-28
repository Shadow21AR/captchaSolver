#!/usr/bin/env python3
"""Arithmetic image CAPTCHA solver — ddddocr + palette cleanup, no GPU, no model download.

Usage:
    python3 solver.py captcha.png            # prints the numeric answer
    python3 solver.py captcha.png --debug    # show each preprocessing variant's OCR
    python3 solver.py captcha.png --all      # print ranked fallback candidates too

Setup:  pip install ddddocr Pillow numpy
Note:   CAPTCHAs are single-use and bound to the session; on 'Invalid captcha code.'
        fetch a fresh PNG and run again.
"""
import argparse
import io
import re
import sys
from collections import Counter

import numpy as np
from PIL import Image, ImageFilter

try:
    import ddddocr
except ImportError:
    sys.exit("ddddocr is required: pip install ddddocr")

# The 4 flat glyph colours and the light grey CAPTCHA background.
PALETTE = np.array([(142, 68, 173), (44, 62, 80), (192, 57, 43), (22, 160, 133)], dtype=np.int16)
BG = np.array((231, 237, 239), dtype=np.int16)

# Characters ddddocr occasionally substitutes for printed digits / operators.
DIGIT_MAP = {'O': '0', 'o': '0', 'D': '0', 'l': '1', 'i': '1', 'I': '1',
             'Z': '2', 'z': '2', 'S': '5', 's': '5', 'B': '8', 'G': '6', 'g': '9'}
PLUS_CHARS = set('+土十tT士±')
MINUS_CHARS = set('-—_~')
MUL_CHARS = set('xX*×')
EXPR_RE = re.compile(r'\d+(?:[+\-*]\d+)+')


def to_png(mask, up=3, pad=24, dilate=0):
    """Render a boolean foreground mask as padded black-on-white PNG bytes."""
    im = Image.fromarray(np.where(mask, 0, 255).astype(np.uint8))
    if dilate:
        im = im.filter(ImageFilter.MaxFilter(2 * dilate + 1))
    if up > 1:
        im = im.resize((im.width * up, im.height * up), Image.Resampling.LANCZOS)
    out = Image.new('L', (im.width + 2 * pad, im.height + 2 * pad), 255)
    out.paste(im, (pad, pad))
    buf = io.BytesIO()
    out.save(buf, format='PNG')
    return buf.getvalue()


def make_variants(path):
    """Return several renderings of the same CAPTCHA for OCR voting."""
    rgb = np.array(Image.open(path).convert('RGB')).astype(np.int16)
    dist_bg = np.abs(rgb - BG).sum(axis=2)
    dist_col = np.abs(rgb[:, :, None, :] - PALETTE[None, None, :, :]).sum(axis=3)
    fg = (dist_col.min(axis=2) < dist_bg) & (dist_bg > 35)

    variants = {'raw': open(path, 'rb').read()}
    for up in (2, 3):
        variants[f'bw{up}'] = to_png(fg, up=up)

    # Light noise removal: erase 1px strokes, then heal thick glyph strokes.
    padded = np.pad(fg.astype(np.uint8), 1)
    count = sum(padded[dy:dy + fg.shape[0], dx:dx + fg.shape[1]]
                for dy in range(3) for dx in range(3))
    variants['denoise'] = to_png(count >= 3, up=3, dilate=1)

    # Individual colour channels rescue glyphs buried under same-colour noise.
    for i in range(4):
        variants[f'c{i}'] = to_png((dist_col[:, :, i] < dist_bg) & (dist_col[:, :, i] < 90), up=3)
    return variants


def normalize(text):
    """Map OCR substitutions to digits/operators and extract arithmetic expressions."""
    out = []
    for ch in text:
        if ch in DIGIT_MAP:
            out.append(DIGIT_MAP[ch])
        elif ch in PLUS_CHARS:
            out.append('+')
        elif ch in MINUS_CHARS:
            out.append('-')
        elif ch in MUL_CHARS:
            out.append('*')
        elif ch.isdigit() or ch in '+-*':
            out.append(ch)
    return EXPR_RE.findall(''.join(out))


def eval_expr(expr):
    """Safely evaluate a + - * expression of non-negative integers."""
    if not EXPR_RE.fullmatch(expr):
        raise ValueError(f'unsafe expression: {expr!r}')
    total, sign, term, digits = 0, 1, 1, ''
    for ch in expr + '+':
        if ch in '+-':
            if digits:
                total += sign * term * int(digits)
            sign = 1 if ch == '+' else -1
            term, digits = 1, ''
        elif ch == '*':
            term *= int(digits)
            digits = ''
        else:
            digits += ch
    return total


def fallback_candidates(texts):
    """When the operator was dropped by OCR, guess plausible A+B / A-B expressions.

    Returns (expression -> score); favour balanced operands and '+' over '-'.
    """
    digits = max((re.sub(r'\D', '', t) for t in texts), key=len, default='')
    cands = Counter()
    n = len(digits)
    if 2 <= n <= 5:
        for split in range(1, n):
            balance = 1 if abs(split - n / 2) <= 0.5 else 0
            a, b = digits[:split], digits[split:]
            cands[f'{a}+{b}'] += 2 + balance
            cands[f'{a}-{b}'] += 1 + balance
        if n >= 3:
            cands['+'.join(digits)] += 1            # e.g. '345' -> '3+4+5'
            cands[f'{digits[:-2]}+{digits[-2]}+{digits[-1]}'] += 1  # '2513' -> '25+1+3'
    return cands


def solve(path, debug=False):
    ocr = ddddocr.DdddOcr(show_ad=False)
    variants = make_variants(path)
    votes = Counter()
    raw_texts = []
    for name, png in variants.items():
        raw = ocr.classification(png)
        raw_texts.append(raw)
        for e in normalize(raw):
            votes[e] += 2 if name in ('bw2', 'bw3') else 1
        if debug:
            print(f'  {name:8s} -> {raw!r:16s} exprs={normalize(raw)}')

    if votes:
        # prefer most votes, then the most complete expression
        ordered = sorted(votes.items(), key=lambda kv: (-kv[1], -len(kv[0])))
        confidence = 'high' if sum(votes.values()) >= 3 else 'low'
        ranked = [(e, eval_expr(e), w) for e, w in ordered]
        return ordered[0][0], eval_expr(ordered[0][0]), confidence, ranked

    cands = fallback_candidates(raw_texts)
    if cands:
        ordered = sorted(cands.items(), key=lambda kv: (-kv[1], len(kv[0])))
        ranked = [(e, eval_expr(e), w) for e, w in ordered]
        return ordered[0][0], eval_expr(ordered[0][0]), 'low', ranked
    return None, None, 'none', []


def main():
    ap = argparse.ArgumentParser(description='Solve arithmetic image CAPTCHAs')
    ap.add_argument('image', help='path to captcha PNG')
    ap.add_argument('--debug', action='store_true', help='show OCR output for each variant')
    ap.add_argument('--all', action='store_true', help='list ranked fallback expressions')
    args = ap.parse_args()

    expr, answer, confidence, ranked = solve(args.image, debug=args.debug)
    if expr is None:
        print('COULD NOT READ', file=sys.stderr)
        sys.exit(1)
    if args.debug:
        print(f'  => expression={expr} answer={answer} confidence={confidence}')
        for e, val, w in ranked:
            print(f'  {e} = {val}  (votes {w})')
    elif args.all:
        for e, val, w in ranked:
            print(f'  {e} = {val}  (votes {w})', file=sys.stderr)
    print(answer)


if __name__ == '__main__':
    main()
