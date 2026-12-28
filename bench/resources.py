#!/usr/bin/env python3
"""Peak memory, GPU power and GPU energy of tsplash, and of transcribe.cpp beside it.

    make build/monitor.dylib
    bench/resources.py --model DIR --audio en:english.wav --audio zh:chinese.wav \\
        [--draft DIR] [--gguf FILE --transcribe-cli PATH] [--batch 1 8] [--runs 10]

Leave the Mac alone while it runs: power is the whole GPU's. bench/monitor.mm says
what is measured. Each engine runs twice a turn, transcribing 2 times and then
`runs` times more; the difference in energy leaves out loading the model. Those
`runs` should take a second or more, for the peak over 500 ms. Peaks are the highest
of all turns, the energy is the median. Timing belongs to compare.py.
"""
import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FEW = 2


def monitored(command):
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory, "out.json")
        env = {**os.environ, "MONITOR_OUT": str(out), "DYLD_INSERT_LIBRARIES": str(ROOT / "build/monitor.dylib")}
        subprocess.run(command, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return json.loads(out.read_text())


def tsplash(args, language, audio, batch, repeat, extra):
    return monitored([ROOT / "build/tsplash", "--model", args.model, "--language", language, "--batch", str(batch),
                      "--repeat", str(repeat), "--json", *extra, *[audio] * batch])


def transcribe_cpp(args, language, audio, batch, repeat, _):
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as listing:
        listing.write(f"{Path(audio).resolve()}\n" * batch * repeat)
        listing.flush()
        return monitored([args.transcribe_cli, "-m", args.gguf, "-l", language, "--timestamps", "none",
                          "--batch", listing.name, "--batch-jsonl", "--batch-size", str(batch)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--audio", action="append", required=True, help="LANGUAGE:FILE; repeat for more")
    parser.add_argument("--draft")
    parser.add_argument("--gguf")
    parser.add_argument("--transcribe-cli")
    parser.add_argument("--batch", type=int, nargs="+", default=[1])
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--turns", type=int, default=2)
    parser.add_argument("--pause", type=float, default=1.5, help="seconds before a run")
    args = parser.parse_args()
    if bool(args.gguf) != bool(args.transcribe_cli):
        parser.error("--gguf and --transcribe-cli go together")
    engines = [("tsplash", tsplash, [])]
    if args.draft:
        engines.append(("tsplash, draft", tsplash, ["--draft", args.draft]))
    if args.gguf:
        engines.append(("transcribe.cpp", transcribe_cpp, []))
    print("| Recording | Batch | Engine | Footprint, MB | Metal, MB | GPU peak, W | GPU peak, % | J a recording |\n"
          "|---|---|---|---|---|---|---|---|")
    for item in args.audio:
        language, audio = item.split(":", 1)
        for batch in args.batch:
            rows = {name: [] for name, _, _ in engines}
            energy = {name: [] for name, _, _ in engines}
            for _ in range(args.turns):
                for name, run, extra in engines:
                    pair = []
                    for repeat in (FEW, FEW + args.runs):
                        time.sleep(args.pause)
                        pair.append(run(args, language, audio, batch, repeat, extra))
                    rows[name] += pair
                    energy[name].append((pair[1]["gpu_joules"] - pair[0]["gpu_joules"]) / args.runs / batch)
            for name, found in rows.items():
                peak = {key: max(r[key] for r in found) for key in found[0]}
                spread = "/".join(f"{e:.2f}" for e in energy[name])
                print(f"| {Path(audio).name} | {batch} | {name} | {peak['footprint_bytes'] / 1e6:.0f} | "
                      f"{peak['metal_bytes'] / 1e6:.0f} | {peak['gpu_peak_watts']:.1f} | "
                      f"{peak['gpu_peak_percent']:.0f} | {statistics.median(energy[name]):.2f} ({spread}) |",
                      flush=True)


if __name__ == "__main__":
    main()
