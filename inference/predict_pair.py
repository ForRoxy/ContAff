# SPDX-License-Identifier: MIT
"""Predict native and adapted A - B contact changes on one canonical point cloud."""

from .common import arguments, infer, output_directory
from .render import save_predictions


def main(argv=None):
    args = arguments(__doc__, True, argv)
    points, maps = infer(args)
    with output_directory(args.output) as folder:
        save_predictions(folder, points, maps)
    print(f"Saved {', '.join(maps)} and preview.png to {args.output}")


if __name__ == "__main__":
    main()
