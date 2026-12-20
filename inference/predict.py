# SPDX-License-Identifier: MIT
"""Predict a pointwise contact heatmap from one interaction."""

from .common import arguments, infer, output_directory
from .render import save_predictions


def main(argv=None):
    args = arguments(__doc__, False, argv)
    points, maps = infer(args)
    with output_directory(args.output) as folder:
        save_predictions(folder, points, maps)
    print(f"Saved {', '.join(maps)} and preview.png to {args.output}")


if __name__ == "__main__":
    main()
