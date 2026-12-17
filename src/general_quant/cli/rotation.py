"""Offline release entry point."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Run or verify the industry rotation study."
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("demo", "panel"):
        p = modes.add_parser(
            name,
            help="generated synthetic example"
            if name == "demo"
            else "independent input bank",
        )
        p.add_argument(
            "--output", type=Path, required=True, help="fresh output directory"
        )
        p.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1))
        if name == "panel":
            p.add_argument("--input", type=Path, required=True)
    p = modes.add_parser(
        "verify", help="reconcile holdings, performance and optional reference values"
    )
    p.add_argument("run", type=Path)
    p.add_argument("--expected", type=Path)
    args = parser.parse_args()
    if args.mode == "verify":
        from general_quant.pipelines.rotation_verify import verify

        verify(args.run, args.expected)
        print(
            "Verified file digests, model complexity, risk constraints, costs and paired returns."
        )
        return
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    from general_quant.pipelines.rotation import run

    info = run(args.output, args.workers, getattr(args, "input", None))
    print(f"{info['source']} study completed with {info['workers']} workers")
    for name, record in sorted(info["outputs"].items()):
        print(f"  {name}  {record['rows']} rows")


if __name__ == "__main__":
    main()
