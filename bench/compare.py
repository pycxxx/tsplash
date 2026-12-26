#!/usr/bin/env python3
"""Times tsplash, and transcribe.cpp beside it, on the same recordings.

    bench/compare.py --model DIR --audio en:english.wav --audio zh:chinese.wav \\
        [--draft DIR] [--gguf FILE --transcribe-cli PATH] [--batch 1 8]

The engines take turns, a few runs at a time with a pause before each, since
GPUs slow down under a sustained load. Each turn's first run is not counted.
Prints medians in milliseconds a recording.
"""
import argparse
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def tsplash(args, language, audio, batch, extra):
    out = subprocess.run(
        [ROOT / "build/tsplash", "--model", args.model, "--language", language, "--batch", str(batch),
         "--repeat", str(args.runs + 1), "--json", *extra, *[audio] * batch],
        check=True, capture_output=True, text=True).stdout
    rows = [json.loads(line) for line in out.splitlines()][batch::batch]
    return [{"encoder": r["encoder_ms"] / batch, "decoder": r["decoder_ms"] / batch,
             "total": r["total_ms"] / batch, "text": r["text"]} for r in rows]


def transcribe_cpp(args, language, audio, batch, _):
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as listing:
        listing.write(f"{Path(audio).resolve()}\n" * batch * (args.runs + 1))
        listing.flush()
        out = subprocess.run(
            [args.transcribe_cli, "-m", args.gguf, "-l", language, "--timestamps", "none",
             "--batch", listing.name, "--batch-jsonl", "--batch-size", str(batch)],
            check=True, capture_output=True, text=True).stdout
    rows = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    rows = [r for r in rows if "decode_ms" in r]
    if len(rows) != batch * (args.runs + 1):
        raise SystemExit(f"transcribe.cpp reported {len(rows)} results for {batch * (args.runs + 1)} recordings")
    return [{"encoder": r["encode_ms"], "decoder": r["decode_ms"],
             "total": r["mel_ms"] + r["encode_ms"] + r["decode_ms"], "text": r.get("text", "")}
            for r in rows[batch:]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--audio", action="append", required=True, help="LANGUAGE:FILE; repeat for more")
    parser.add_argument("--draft")
    parser.add_argument("--gguf")
    parser.add_argument("--transcribe-cli")
    parser.add_argument("--batch", type=int, nargs="+", default=[1])
    parser.add_argument("--runs", type=int, default=3, help="counted runs a turn")
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--pause", type=float, default=3, help="seconds before a turn")
    args = parser.parse_args()
    if bool(args.gguf) != bool(args.transcribe_cli):
        parser.error("--gguf and --transcribe-cli go together")
    engines = [("tsplash", tsplash, [])]
    if args.draft:
        engines.append(("tsplash, draft", tsplash, ["--draft", args.draft]))
    if args.gguf:
        engines.append(("transcribe.cpp", transcribe_cpp, []))
    print("| Recording | Batch | Engine | Encoder | Decoder | Total |\n|---|---|---|---|---|---|")
    for item in args.audio:
        language, audio = item.split(":", 1)
        for batch in args.batch:
            rows = {name: [] for name, _, _ in engines}
            for _ in range(args.turns):
                for name, run, extra in engines:
                    time.sleep(args.pause)
                    rows[name] += run(args, language, audio, batch, extra)
            for name, results in rows.items():
                cells = [f"{statistics.median(r[k] for r in results):.1f}" for k in ("encoder", "decoder", "total")]
                print(f"| {Path(audio).name} | {batch} | {name} | {' | '.join(cells)} |", flush=True)


if __name__ == "__main__":
    main()
