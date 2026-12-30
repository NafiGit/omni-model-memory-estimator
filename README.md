# omni-model-memory-estimator

## The problem

A model's download size does not tell you whether it fits your GPU or RAM.
The runtime needs memory beyond the weights, and omni models can ship extra
vision, audio and TTS files next to the main one. A 21.17 GB GGUF Q4 main file
looks safe on a 28 GB budget. Add 3.50 GB of parts and 20% overhead and the
estimate is 29.60 GB: it does not fit.

This estimator does that sum:

    total = (main weights + modality parts) x (1 + overhead%) + extra GB

It reports FIT when `total <= memory`.

## CLI

Python 3, standard library only.

    python3 estimator.py --variant gguf-q4 --memory-gb 32
    python3 estimator.py --variant gptq --memory-gb 24
    python3 estimator.py --variant bf16 --memory-gb 96 --overhead-percent 30 --extra-gb 4
    python3 estimator.py --weights-gb 8.5 --memory-gb 12 --json

| Flag | Meaning |
|---|---|
| `--variant` | MiniCPM-o 5.5 preset (see below) |
| `--weights-gb` | Weight size of any other model, all files added together. Use instead of `--variant` |
| `--memory-gb` | Memory available (required) |
| `--overhead-percent` | Overhead on weights and parts (default 20) |
| `--extra-gb` | Flat amount added after overhead, such as live video context (default 0) |
| `--json` | Machine-readable output, rounded to 2 decimals |

Exit status is `0` for FIT, `1` for NO FIT and `2` for bad arguments, so scripts
can check it.

## Web

Open `index.html` in a browser. It is one file with no network requests, uses
the same presets and formula, and updates as you type or drag.

## Presets

| Variant | Main (GB) | Extra parts (GB) | Estimate at 20% (GB) |
|---|---:|---:|---:|
| `bf16` | 71.9 | 0 | 86.28 |
| `gptq` | 24.14 | 0 | 28.97 |
| `awq` | 24.14 | 0 | 28.97 |
| `gguf-q4` | 21.17 | 3.50 | 29.60 |
| `gguf-q8` | 36.9 | 3.50 | 48.48 |

File size source: OpenBMB release reporting, Dec 29 2026. Check the files you
actually download, as releases can change.

## Limits

- The overhead is an estimate, not a guarantee. 20% is a starting default, not a
  measurement. Nothing here has been benchmarked.
- Real use depends on runtime, context length, batch size and what else is using
  the memory. Live video context adds memory; budget for it with `--extra-gb`.
- A FIT with little headroom can still run out of memory.
- Only one memory pool is modelled: no multi-GPU split or CPU offload.
- GB is compared as entered. If your tool reports GiB, convert first
  (1 GiB = 1.074 GB).
- FIT says nothing about speed, or whether your runtime supports the format.

## Tests

    python3 -m unittest -v

One test also checks the web page's math against Python; it is skipped if
Node.js is not installed.

## Screenshots

![Estimator showing FIT for GGUF Q4 on 32 GB](screenshot-fit.png)

![Estimator showing NO FIT for BF16 on 80 GB](screenshot-nofit.png)

Preset sizes are from OpenBMB's MiniCPM-o 5.5 release reporting on Dec 29, 2026: https://github.com/OpenBMB/MiniCPM-o
