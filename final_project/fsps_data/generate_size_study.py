"""Generate a nested training pool with the pilot validation/test sizes.

Run in sed: python generate_size_study.py --train-size 8192 \
    --sps-home /Users/bcjin/AstroSoftware/fsps
Additional arguments are forwarded to generate.py (e.g. --max-new or --plan-only).
"""
import argparse
from pathlib import Path
import sys

import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-size', type=int, default=8192)
    args, remaining = parser.parse_known_args()
    n = args.train_size
    if n < 2 or n & (n - 1):
        parser.error('--train-size must be a power of two, at least 2')
    if any(arg.split('=')[0] == '--preset' for arg in remaining):
        parser.error('This wrapper sets its own size_study preset')
    generate.PRESETS['size_study'] = (n, 256, 512)
    output = Path(__file__).resolve().parent / 'data' / f'size_study_{n}'
    sys.argv = [sys.argv[0], '--preset', 'size_study', '--output', str(output), *remaining]
    generate.main()


if __name__ == '__main__':
    main()
