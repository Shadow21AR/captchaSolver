# captchaSolver

A small, fully local solver for noisy arithmetic image CAPTCHAs: 4 flat glyph colours over 1 px same-colour noise lines, jittered/rotated digits, `+` / `-` / `x` operators.

No GPU, no cloud API, no training, no telemetry. Just `ddddocr` (bundled ONNX model) plus palette preprocessing and consensus scoring across 24 renderings of the same image. ~0.45 s per solve on CPU.

> [!WARNING]
> **Authorised use only.** Only run this against systems you own or have explicit written permission to test. Solving CAPTCHAs may violate a target's terms of service or local law; you are responsible for checking that before use.
>
> Do **not** send session cookies, CSRF tokens, page HTML or personal data to any third-party solving service - this tool keeps everything on your machine for that reason. Provided as-is, with no warranty; answers are not guaranteed on every challenge.

## Setup

Python 3.9+ on CPU. Install from `requirements.txt`:

```bash
$ python3 -m venv .venv
$ source .venv/bin/activate
$ pip install -r requirements.txt
```

Or install into your current Python environment:

```bash
$ python3 -m pip install -r requirements.txt
```


## Usage

```bash
python3 solver.py image.png          # prints ONLY the numeric answer
python3 solver.py image.png --debug  # per-variant OCR, confidence, ranked expressions
python3 solver.py image.png --all    # ranked expressions on stderr
python3 benchmark.py dataset         # run over a folder of PNGs
```

Stdout is a single clean number by default, so it can be piped or called from other programs:

```python
from solver import solve

expr, answer, confidence, ranked = solve("dataset/033.png")
print(answer)  # 46
```

## Examples

| Image | Expression | Answer | Confidence |
| :---: | :--- | :---: | :---: |
| ![000](dataset/000.png) | `8*2` | **16** | high |
| ![017](dataset/017.png) | `44-9` | **35** | high |
| ![026](dataset/026.png) | `31-15` | **16** | high |
| ![032](dataset/032.png) | `46-3` | **43** | high |
| ![033](dataset/033.png) | `32+14` | **46** | high |
| ![048](dataset/048.png) | `21-10` | **11** | high |

## Dataset and benchmark

`dataset/` contains 50 challenge PNGs (`000.png`..`049.png`) and `manifest.json` with their SHA-256 hashes and sizes. Running `benchmark.py dataset` prints one line per PNG: filename, expression, numeric answer, and confidence.

```text
000.png  8*2          =    16  [high]
001.png  46+18        =    64  [high]
002.png  4*3          =    12  [high]
003.png  3*9          =    27  [high]
004.png  47+11        =    58  [low]
005.png  9*7          =    63  [high]
006.png  3*4          =    12  [high]
007.png  8*9          =    72  [high]
008.png  5*3          =    15  [high]
009.png  49-9         =    40  [high]
010.png  5*7          =    35  [high]
011.png  43+17        =    60  [high]
012.png  40+33        =    73  [high]
013.png  37+15        =    52  [low]
014.png  12+32        =    44  [high]
015.png  8*2          =    16  [high]
016.png  19+33        =    52  [high]
017.png  44-9         =    35  [high]
018.png  50+26        =    76  [high]
019.png  42+14        =    56  [high]
020.png  23+14        =    37  [high]
021.png  7+10         =    17  [low]
022.png  2*8          =    16  [high]
023.png  27-9         =    18  [high]
024.png  9*9          =    81  [high]
025.png  7*8          =    56  [high]
026.png  31-15        =    16  [high]
027.png  50+8         =    58  [high]
028.png  34+20        =    54  [high]
029.png  28-15        =    13  [high]
030.png  7*5          =    35  [high]
031.png  30-9         =    21  [high]
032.png  46-3         =    43  [high]
033.png  32+14        =    46  [high]
034.png  7*3          =    21  [high]
035.png  8*8          =    64  [high]
036.png  35-16        =    19  [low]
037.png  4*5          =    20  [high]
038.png  9*9          =    81  [high]
039.png  35-7         =    28  [high]
040.png  19+11        =    30  [low]
041.png  5*7          =    35  [high]
042.png  4*8          =    32  [high]
043.png  3*3          =     9  [high]
044.png  45-6         =    39  [low]
045.png  22-15        =     7  [low]
046.png  9*6          =    54  [high]
047.png  49+14        =    63  [low]
048.png  21-10        =    11  [high]
049.png  7*3          =    21  [high]
```

When confidence is `low`, check `--all` / `--debug` or fetch a fresh challenge and retry - these images are typically single-use and session-bound.

## How it works

1. **Palette classification** - pixels are classified against the 4 exact glyph colours and the light grey background; 1 px same-colour noise strokes are dropped by keeping only pixels with >=3-4 same-colour neighbours while glyph strokes (2-3 px thick) survive.
2. **24 renderings** - raw, B/W 2x and 3x, light denoise, 8 tolerance/thickness combinations (with and without 2x2 dilation), 4 tolerance-threshold exact-colour masks, and 4 per-colour channels (raw, exact, thickness-filtered). Each is drawn black-on-white, upscaled and padded so the CNN does not swallow thin `+` / `-` operators.
3. **Consensus scoring** - OCR substitutions are mapped back to digits/operators (`土/十/主/王/t`->`+`, `一/三`->`-`, `x/×`->`*`, `o/O`->`0`, `l/i`->`1`, ...). Plausible `A op B` expressions are generated from digit runs seen across renderings and scored by longest-common-subsequence digit agreement plus weighted operator votes, with extra trust in the unfiltered views.
4. **Safe evaluation** - the winning expression is validated against a strict regex and evaluated without `eval`.

Fallback: when no operator is recognised at all, `fallback_candidates()` guesses balanced `A+B` / `A-B` splits and reports low confidence.

## Limitations

- Heavily overlapped expressions can still confuse `1`/`7`/`4` or lose an operator, leading to misgrouped digits. Low-confidence answers should be checked or retried with a fresh challenge.

## License

[MIT](LICENSE) - same permissive license as `ddddocr`. The warning at the top is usage guidance, not a legal restriction in the license; you're responsible for using this only where permitted.
- Palette constants at the top of `solver.py` are specific to this CAPTCHA style; adjust `PALETTE` / `BG` for a different scheme.
