#!/usr/bin/env python3
"""Thin subprocess adapter for the unchanged Kadmon 2018 implementation."""

import argparse
import json
import pathlib
import sys
import time
import types

import numpy as np

ITERATION_TIMES: list[float] = []
ITERATION_START = 0.0


def ensure_tqdm_compatibility() -> None:
    """Instrument the tiny tqdm API used once per Kadmon iteration."""

    class Progress:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            del exc_type, exc_value, traceback
            return False

        def update(self, *args, **kwargs):
            del args, kwargs
            ITERATION_TIMES.append(time.perf_counter() - ITERATION_START)

    module = types.ModuleType("tqdm")
    module.tqdm = Progress
    module.trange = lambda *args, **kwargs: range(*args)
    sys.modules["tqdm"] = module


def read_fortran_array(path: pathlib.Path, shape: tuple[int, ...]) -> np.ndarray:
    return np.fromfile(path, dtype="<f8").reshape(shape, order="F")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--max-iters", type=int, default=100)
    parser.add_argument("--damping", type=float, default=0.5)
    parser.add_argument("--conv", type=float, default=1e-12)
    parser.add_argument("--init", type=int, default=1)
    args = parser.parse_args()

    ensure_tqdm_compatibility()
    sys.path.insert(0, str(pathlib.Path(args.source_dir).resolve()))
    from AMP_TCA import Gauss_Prior, TCA  # pylint: disable=import-error

    input_dir = pathlib.Path(args.input_dir)
    metadata = json.loads((input_dir / "metadata.json").read_text())
    dimensions = tuple(metadata["dimensions"])
    rank = metadata["rank"]
    observed = read_fortran_array(input_dir / "observed.bin", dimensions)
    x0 = read_fortran_array(input_dir / "x0.bin", (dimensions[0], rank))
    y0 = read_fortran_array(input_dir / "y0.bin", (dimensions[1], rank))
    z0 = read_fortran_array(input_dir / "z0.bin", (dimensions[2], rank))
    noise_variance = float(metadata["noise_variance"])
    seed = int(metadata["seed"])
    np.random.seed(seed)

    # The progress hook records elapsed time at each reference iteration.
    global ITERATION_START  # pylint: disable=global-statement
    ITERATION_START = time.perf_counter()
    (x_hat, y_hat, z_hat), _, mse_history = TCA(
        observed,
        noise_variance,
        x0,
        y0,
        z0,
        Gauss_Prior(),
        init=args.init,
        maxIt=args.max_iters,
        damping=args.damping,
        conv=args.conv,
    )
    runtime = time.perf_counter() - ITERATION_START
    tensor_history = np.asarray([entry[3] for entry in mse_history])

    np.savez_compressed(
        args.output,
        x=x_hat,
        y=y_hat,
        z=z_hat,
        nrmse_history=tensor_history,
        timing_history=np.asarray([0.0, *ITERATION_TIMES]),
        runtime=np.asarray(runtime),
    )
    print(json.dumps({"runtime": runtime, "iterations": len(tensor_history) - 1}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
