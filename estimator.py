#!/usr/bin/env python3
"""Estimate whether an omni model fits in GPU/RAM memory.

total = (main weights + extra modality parts) * (1 + overhead%) + extra GB

Exit status: 0 = FIT, 1 = NO FIT, 2 = bad arguments.
"""
import argparse
import json
import math
import sys

# variant: (main weights GB, extra vision/audio/TTS parts GB)
PRESETS = {
    "bf16": (71.9, 0.0),
    "gptq": (24.14, 0.0),
    "awq": (24.14, 0.0),
    "gguf-q4": (21.17, 3.50),
    "gguf-q8": (36.9, 3.50),
}
DEFAULT_OVERHEAD = 20.0


def estimate(main_gb, memory_gb, parts_gb=0.0,
             overhead_percent=DEFAULT_OVERHEAD, extra_gb=0.0):
    """Return the estimate as a dict. Raises ValueError on invalid numbers."""
    values = {"weights": main_gb, "memory": memory_gb, "parts": parts_gb,
              "overhead percent": overhead_percent, "extra": extra_gb}
    for name, value in values.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite number >= 0")
    if main_gb == 0 or memory_gb == 0:
        raise ValueError("weights and memory must be greater than 0")

    weights = main_gb + parts_gb
    total = weights * (1 + overhead_percent / 100) + extra_gb
    headroom = memory_gb - total
    return {
        "main_gb": main_gb,
        "parts_gb": parts_gb,
        "weights_gb": weights,
        "overhead_percent": overhead_percent,
        "extra_gb": extra_gb,
        "total_gb": total,
        "memory_gb": memory_gb,
        "headroom_gb": headroom,
        "fits": headroom >= -1e-9,  # tolerate float error on exact fits
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Will this model fit? Estimate, not a guarantee.",
        epilog="Exit status: 0 = FIT, 1 = NO FIT, 2 = bad arguments.")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--variant", choices=PRESETS,
                       help="MiniCPM-o 5.5 preset")
    model.add_argument("--weights-gb", type=float,
                       help="weight file size of any other model")
    parser.add_argument("--memory-gb", type=float, required=True,
                        help="GPU VRAM or RAM available")
    parser.add_argument("--overhead-percent", type=float,
                        default=DEFAULT_OVERHEAD,
                        help="runtime overhead on all weights (default: 20)")
    parser.add_argument("--extra-gb", type=float, default=0.0,
                        help="flat extra memory, e.g. live video context; "
                             "added after overhead (default: 0)")
    parser.add_argument("--json", action="store_true", help="JSON output")
    args = parser.parse_args(argv)

    main_gb, parts_gb = (PRESETS[args.variant] if args.variant
                         else (args.weights_gb, 0.0))
    try:
        r = estimate(main_gb, args.memory_gb, parts_gb,
                     args.overhead_percent, args.extra_gb)
    except ValueError as err:
        parser.error(str(err))

    if args.json:
        out = {k: round(v, 2) if isinstance(v, float) else v
               for k, v in r.items()}
        print(json.dumps({"variant": args.variant or "custom", **out}, indent=2))
    else:
        parts = (f" ({r['main_gb']:.2f} main + {r['parts_gb']:.2f} "
                 "vision/audio/TTS)" if r["parts_gb"] else "")
        print(f"Weights:         {r['weights_gb']:.2f} GB{parts}")
        print(f"Estimated total: {r['total_gb']:.2f} GB "
              f"({r['overhead_percent']:g}% overhead + "
              f"{r['extra_gb']:g} GB extra)")
        print(f"Memory:          {r['memory_gb']:.2f} GB")
        print(f"Headroom:        {r['headroom_gb']:.2f} GB")
        print("Result:          " + ("FIT" if r["fits"] else "NO FIT"))
    return 0 if r["fits"] else 1


if __name__ == "__main__":
    sys.exit(main())
