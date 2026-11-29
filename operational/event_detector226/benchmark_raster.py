"""Compare both rasterizers on identical in-memory causal sensor packets."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from e_jepa_ttc.data.eap import EAPEventReader
from operational.event_detector226.data import raster
from operational.event_detector226.native_raster import NativeRaster


def run(eap: Path, cache: Path, library: Path, output: Path, parallel: bool = False) -> None:
    native = NativeRaster(library, parallel=parallel)
    rows = []
    for i, path in enumerate(sorted((cache / "panel").glob("*.npz"))):
        with np.load(path) as arc:
            end = int(arc["ends"][8]) // 1000 * 1000
        with EAPEventReader(eap / "data/train" / path.stem / "events.h5") as reader:
            packet = reader.read_window(end - 40000, end)
        outputs = {}
        row = dict(sequence=path.stem, events=len(packet["x"]))
        for label, fn in (
            [("numpy", raster), ("native", native)]
            if i % 2 == 0
            else [("native", native), ("numpy", raster)]
        ):
            start = perf_counter_ns()
            outputs[label] = fn(packet)
            row[label] = (perf_counter_ns() - start) / 1e6
        if not np.array_equal(outputs["numpy"], outputs["native"]):
            raise ValueError(path.stem)
        rows.append(row)
    summary = {
        label: {f"p{q}_ms": float(np.percentile([r[label] for r in rows], q)) for q in (50, 95)}
        for label in ("native", "numpy")
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            dict(summary=summary, rows=rows, pixel_parity=True, parallel=parallel), indent=2
        ),
        encoding="utf-8",
    )
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "eap", "library", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--parallel", action="store_true")
    run(**vars(p.parse_args()))
