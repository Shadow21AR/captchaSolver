#!/usr/bin/env python3
"""Run the solver over a folder of CAPTCHA PNGs and print one result per file.

Usage: python3 benchmark.py dataset [--all]
"""
import argparse
import glob
import os

from solver import solve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder')
    ap.add_argument('--all', action='store_true', help='include ranked expressions')
    args = ap.parse_args()

    for path in sorted(glob.glob(os.path.join(args.folder, '*.png'))):
        expr, answer, conf, ranked = solve(path)
        line = f'{os.path.basename(path)}  {str(expr):12s} = {str(answer):>5s}  [{conf}]'
        if args.all:
            line += '  ' + ' | '.join(f'{e}={v}({w:.1f})' for e, v, w in ranked[:5])
        print(line, flush=True)


if __name__ == '__main__':
    main()
