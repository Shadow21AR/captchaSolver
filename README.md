# captchaSolver

A small, fully local solver for noisy arithmetic image CAPTCHAs — 4 flat glyph colours over 1 px same-colour noise lines, jittered/rotated digits, `+` / `-` / `x` operators.

No GPU, no cloud API, no training, no telemetry. Just `ddddocr` (bundled ONNX model) plus a few lines of colour/palette preprocessing and voting across 8 renderings of the same image. ~0.75 s per solve on CPU.

> [!WARNING]
> **Authorised use only.** Only run this against systems you own or have explicit written permission to test. Solving CAPTCHAs may violate a target's terms of service or local law; you are responsible for checking that before use.
>
> Do **not** send session cookies, CSRF tokens, page HTML or personal data to any third-party solving service — this tool keeps everything on your machine for that reason. Provided as-is, with no warranty; accuracy is not guaranteed on every challenge.

## Setup

```bash
python3 -m venv .venv
pip install ddddocr      # pulls Pillow, numpy, onnxruntime + common.onnx
```

## Usage

```bash
python3 solver.py image.png          # prints ONLY the numeric answer
python3 solver.py image.png --debug  # per-variant OCR, confidence, ranked candidates
python3 solver.py image.png --all    # ranked fallback candidates on stderr
```

Stdout is a single clean number by default, so it can be piped or called from other programs:

```python
from solver import solve

expr, answer, confidence, ranked = solve("samples/01.png")
print(answer)  # 58
```

## Sample results

| Sample | Challenge | Expression | Answer | Confidence |
| :---: | :--- | :--- | :---: | :---: |
| 01 | ![01](samples/01.png) | `35+23` | **58** | high |
| 02 | ![02](samples/02.png) | `30+26` | **56** | high |
| 03 | ![03](samples/03.png) | `39+8` | **47** | high |
| 04 | ![04](samples/04.png) | `35-13` | **22** | high |
| 05 | ![05](samples/05.png) | `42-17` | **25** | high |
| 06 | ![06](samples/06.png) | `23-13` | **10** | high |
| 07 | ![07](samples/07.png) | `3+45` ❌ | 48 ❌ | **low** |

Samples 01–06 were all solved correctly (verified against human reads). Sample 07 is included deliberately as a **known failure** — see below.

### Known failure (sample 07)

- **Ground truth:** `34-5 = 29`
- **Tool output:** `3+45 = 48` (flagged `[low]`)
- **Why:** the `-` operator was lost to the noise lines and the digits were split into the wrong groups, so the fallback guessed a `+` split. The correct expression `34-5 = 29` still appears in `--all`, just not at the top:

```text
$ .venv/bin/python solver.py samples/07.png --all
  3+45 = 48  (votes 3)
  34+5 = 39  (votes 3)
  3-45 = -42  (votes 2)
  34-5 = 29  (votes 2)      <-- ground truth
  3+4+5 = 12  (votes 2)
48
```

When confidence is `low`, don't trust the first answer — check `--all` or fetch a fresh challenge and retry.

## How it works

1. **Palette quantisation** — pixels are classified against the 4 exact glyph colours and the light grey background, dropping anti-aliasing and colour jitter.
2. **Clean render** — foreground is drawn as black-on-white, upscaled 2–3× and padded, which stops the CNN from swallowing thin `+` / `-` operators.
3. **Voting** — 8 variants (raw, B/W 2×, B/W 3×, light noise removal, and each of the 4 colour channels) are OCR'd; common character substitutions (`土/十/t`→`+`, `一`→`-`, `s`→`5`, `x`→`*`) are normalised and valid arithmetic expressions are voted on (B/W passes weighted 2×).
4. **Safe evaluation** — the winning expression is validated against a strict regex and evaluated without `eval`.

Fallback: when the operator is completely lost, `fallback_candidates()` guesses balanced `A+B` / `A-B` splits and reports low confidence.

## Limitations

- Heavily overlapped expressions can lose an operator or get split into the wrong digit groups (sample 07 above: `34-5` was read as `3+45`). On a `low`-confidence or rejected answer, check `--all` or fetch a fresh challenge and retry — these images are typically single-use and session-bound.

## License

[MIT](LICENSE) — same permissive license as `ddddocr`. The warning at the top is usage guidance, not a legal restriction in the license; you're responsible for using this only where permitted.
- Palette constants at the top of `solver.py` are specific to this CAPTCHA style; adjust `PALETTE` / `BG` for a different scheme.
