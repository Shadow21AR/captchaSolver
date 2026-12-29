#!/usr/bin/env python3
"""Arithmetic image CAPTCHA solver - ddddocr + palette cleanup, no GPU, no model download.

Usage:
    python3 solver.py captcha.png            # prints the numeric answer
    python3 solver.py captcha.png --debug    # show per-variant OCR and ranked candidates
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
PLUS_CHARS = set('+土十tT士±主王丰手毛')
MINUS_CHARS = set('-\u2014_~一二三')
MUL_CHARS = set('xX*×')
EXPR_RE = re.compile(r'\d+(?:[+\-*]\d+)+')

WEIGHTS = {'bw2': 2, 'bw3': 2, 'denoise': 1.5,
           't60n3': 1.5, 't60n4': 1.5, 't20n3': 1.5, 't20n4': 1.2,
           'raw': 1}
FULL_VIEWS = {'raw', 'bw2', 'bw3', 'denoise',
              't20n3', 't20n3d', 't20n4', 't20n4d',
              't60n3', 't60n3d', 't60n4', 't60n4d'}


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


def neighbours(mask):
    """Count 8-connected same-colour neighbours for each pixel (numpy only)."""
    m = np.pad(mask.astype(np.int16), 1, mode='reflect')
    return sum(m[1 + dy:1 + dy + mask.shape[0], 1 + dx:1 + dx + mask.shape[1]]
               for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))


def dilate2(mask):
    """2x2 dilation (numpy only)."""
    m = np.pad(mask.astype(bool), ((1, 0), (1, 0)))
    return m[:-1, :-1] | m[:-1, 1:] | m[1:, :-1] | m[1:, 1:]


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

    # Exact flat-colour masks: 1px noise lines disappear when keeping only
    # pixels with >=3 same-colour neighbours (glyph strokes are 2-3px thick).
    for tol in (20, 60):
        ms = [(dist_col[:, :, i] < tol) for i in range(4)]
        for thr in (3, 4):
            keep = np.zeros(fg.shape, dtype=bool)
            for m in ms:
                keep |= neighbours(m) >= thr
            variants[f't{tol}n{thr}'] = to_png(keep, up=3)
            variants[f't{tol}n{thr}d'] = to_png(dilate2(keep), up=3)

    # Individual colour channels rescue glyphs/operators buried under other colours.
    for i in range(4):
        variants[f'c{i}'] = to_png((dist_col[:, :, i] < dist_bg) & (dist_col[:, :, i] < 90), up=3)
        variants[f'x{i}'] = to_png(dist_col[:, :, i] < 20, up=3)
        variants[f'n{i}'] = to_png(neighbours(dist_col[:, :, i] < 20) >= 3, up=3)
    return variants


def map_chars(text):
    """Map OCR substitutions to digits/operators, keeping unmatched chars out."""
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
    return ''.join(out)


def normalize(text):
    """Extract valid arithmetic expressions from a raw OCR string."""
    return EXPR_RE.findall(map_chars(text))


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
    """When the operator was dropped by OCR, guess plausible A+B / A-B expressions."""
    digits = max((re.sub(r'\D', '', map_chars(t)) for t in texts), key=len, default='')
    cands = Counter()
    n = len(digits)
    if 2 <= n <= 5:
        for split in range(1, n):
            balance = 1 if abs(split - n / 2) <= 0.5 else 0
            a, b = digits[:split], digits[split:]
            cands[f'{a}+{b}'] += 2 + balance
            cands[f'{a}-{b}'] += 1 + balance
        if n >= 3:
            cands['+'.join(digits)] += 1
    return cands


def lcs(a, b):
    dp = [0] * (len(b) + 1)
    for ca in a:
        prev = 0
        for j, cb in enumerate(b, 1):
            tmp = dp[j]
            dp[j] = prev + 1 if ca == cb else max(dp[j], dp[j - 1])
            prev = tmp
    return dp[-1]


def vote_expressions(raw_texts):
    """Baseline voting across renderings, favouring complete expressions."""
    votes = Counter()
    for name, raw in raw_texts.items():
        for e in normalize(raw):
            votes[e] += 2 if name in ('bw2', 'bw3') else 1
    if not votes:
        return None, 'low', []
    ordered = sorted(votes.items(), key=lambda kv: (-kv[1], -len(kv[0])))
    conf = 'high' if sum(votes.values()) >= 3 else 'low'
    return ordered[0][0], conf, ordered


def build_candidates(raw_texts, prior):
    """Score plausible A op B expressions against digit consensus and operator votes."""
    runs, ops, lengths = [], Counter(), Counter()
    for name, raw in raw_texts.items():
        w = WEIGHTS.get(name, 1.0)
        norm = map_chars(raw)
        ds = re.sub(r'\D', '', norm)
        # The unfiltered renderings are the cleanest: trust their digits more.
        if name in ('raw', 'bw2', 'bw3'):
            w *= 3.0
        if name in FULL_VIEWS and 2 <= len(ds) <= 4:
            runs.append((ds, w))
            lengths[len(ds)] += w
        elif name not in FULL_VIEWS:
            for r in re.findall(r'\d+', norm):
                if 2 <= len(r) <= 4:
                    runs.append((r, w * 0.7))
        for o in re.findall(r'[+\-*]', norm):
            ops[o] += w * 3.0
    if not lengths:
        return []
    L = max(l for l, w in lengths.items() if w >= 1.0)
    cands = set()
    for ds, _ in runs:
        for split in range(1, len(ds)):
            a, b = ds[:split], ds[split:]
            if len(a) > 2 or len(b) > 2:
                continue
            ai, bi = int(a), int(b)
            for op in '+-*':
                if op == '*' and (ai > 9 or bi > 9):
                    continue
                if eval_expr(f'{ai}{op}{bi}') < 0:
                    continue
                cands.add(f'{ai}{op}{bi}')
    if prior:
        cands.add(prior)
    ot = sum(ops.values())
    ranked = []
    for c in cands:
        m = re.search(r'[+\-*]', c)
        op, digits = m.group(0), c[:m.start()] + c[m.start() + 1:]
        score = sum((lcs(digits, r) / L) * 3.0 * w for r, w in runs)
        if ot:
            score += 5.0 * ops[op] / ot
        ranked.append((c, eval_expr(c), score))
    return sorted(ranked, key=lambda kv: -kv[2])


_OCR = None


def get_ocr():
    global _OCR
    if _OCR is None:
        _OCR = ddddocr.DdddOcr(show_ad=False)
    return _OCR


def solve(path, debug=False):
    ocr = get_ocr()
    variants = make_variants(path)
    raw_texts = {name: ocr.classification(png) for name, png in variants.items()}
    if debug:
        for name, raw in raw_texts.items():
            print(f'  {name:8s} -> {raw!r:16s} exprs={normalize(raw)}')

    prior, conf, votes = vote_expressions(raw_texts)
    ranked = build_candidates(raw_texts, prior)
    if ranked:
        best, answer, score = ranked[0]
        margin = score - ranked[1][2] if len(ranked) > 1 else score
        confidence = 'high' if (conf == 'high' and best == prior) or margin >= 4 else 'low'
        return best, answer, confidence, ranked

    cands = fallback_candidates(list(raw_texts.values()))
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
        for e, val, w in ranked[:10]:
            print(f'  {e} = {val}  (score {w:.1f})')
    elif args.all:
        for e, val, w in ranked:
            print(f'  {e} = {val}  (score {w:.1f})', file=sys.stderr)
    print(answer)


if __name__ == '__main__':
    main()
