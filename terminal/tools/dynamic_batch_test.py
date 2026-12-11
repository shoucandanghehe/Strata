#!/usr/bin/env python3
"""Exercise V2 dynamic slots in one native --serve process (no tokenizer needed).

  python3 terminal/tools/dynamic_batch_test.py --exe ./strata --config run.json \
      --prompt 32k.ids --out results

run.json: cwd, args (native strings including --batch 2 --prompt-cache 6 and
an ESP vector, excluding --serve), optional env. Use a fresh cache. The prompt
is 32768 comma-separated token IDs, optionally prefixed by GEN N [key=value ...].
results.json reports submission-to-BDONE throughput, not pure decode speed.
TTFT includes queueing; read_ms and decode_ms come from the engine separately.
"""

import argparse
import hashlib
import json
import math
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Request:
    client: int
    ids: list[int]
    expected_reuse: int = 0
    cvec: int = 1
    ckpt: int = 1
    pin: int = 0
    max_new: int = 32
    admitted_ms: float | None = None
    bound_ms: float | None = None
    lanes: list[int] = field(default_factory=list)
    first_progress_ms: float | None = None
    progress_tokens: int = 0
    ttft_ms: float | None = None
    stop_ms: float | None = None
    done_ms: float | None = None
    count: int = 0
    finish: str = ""
    read_ms: float | None = None
    decode_ms: float | None = None
    reused: int | None = None
    prompt_read: int | None = None
    output_sha256: str = ""

    def command(self):
        return (f"BGEN {self.client} {self.max_new} slot_read=1 temperature=0 seed=42 "
                f"cvec={self.cvec} ckpt={self.ckpt} pin={self.pin} {','.join(map(str, self.ids))}\n")

    def result(self):
        return {"prompt_tokens": len(self.ids), **{k: v for k, v in vars(self).items() if k != "ids"}}


def prompt_ids(path):
    text = path.read_text().strip()
    if text.startswith("GEN "):
        _, limit, *keys, text = text.split()
        if not limit.isdecimal() or any("=" not in key for key in keys):
            raise ValueError
    ids = list(map(int, text.split(",")))
    if len(ids) != 32768 or not all(0 <= i < 2**31 for i in ids):
        raise ValueError
    return ids


def events(stream):
    # Drain stdout even while the main thread is writing eight large BGENs.
    lines = queue.Queue()

    def reader():
        for line in stream:
            lines.put((time.monotonic(), line.split()))
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    while True:
        try:
            record = lines.get(timeout=600)
        except queue.Empty:
            raise RuntimeError("no engine response for 600s") from None
        if record is None:
            raise RuntimeError("unexpected engine EOF")
        when, parts = record
        if not parts:
            continue
        kind, *args = parts
        if kind == "ERR":
            raise RuntimeError("KV pool full" if args[:3] == ["KV", "pool", "full:"] else "engine ERR")
        yield when, kind, args, dict(word.split("=", 1) for word in args if "=" in word)


def ready(lines):
    info = {}
    for _, kind, _, fields in lines:
        if kind == "INFO":
            info.update(fields)
        elif kind == "READY":
            break
    for key in ("strata_v2", "dynamic_kv_slots", "dynamic_prefix_cache"):
        if info.get(key) != "1":
            raise RuntimeError(f"missing INFO {key}=1")
    if info.get("batch_slots") != "2" or info.get("cvec", "0") == "0":
        raise RuntimeError("expected two physical slots and a loaded ESP control vector")


def wave(stdin, lines, batch, cancel=None):
    clients = {r.client: r for r in batch}
    digests = {i: hashlib.sha256() for i in clients}
    leader = batch[0]
    admitted = finished = decoding = peak_admitted = peak_decoding = 0
    admitted_before_first = None
    payload = "".join(r.command() for r in batch)
    start = time.monotonic()
    stdin.write(payload)
    stdin.flush()
    for when, kind, args, fields in lines:
        if kind not in ("BADM", "BREBIND", "BPROGRESS", "BT", "BDONE"):
            continue  # DONE is only the admission phase.
        client = int(args[0])
        r = clients.get(client)
        ms = (when - start) * 1000
        if r is None or r.done_ms is not None:
            raise RuntimeError(f"{kind} for unexpected or finished client {client}")
        if kind == "BADM":
            if r.admitted_ms is not None or args[1] != "1":
                raise RuntimeError(f"duplicate or refused admission for {client}")
            r.admitted_ms = ms
            admitted += 1
            peak_admitted = max(peak_admitted, admitted - finished)
        elif r.admitted_ms is None:
            raise RuntimeError(f"{kind} before admission for {client}")
        elif kind == "BREBIND":
            if r.bound_ms is None:
                r.bound_ms = ms
            r.lanes.append(int(fields["lane"]))
        elif kind == "BPROGRESS":
            if r.first_progress_ms is None:
                r.first_progress_ms = ms
            r.progress_tokens = int(args[1])
        elif kind == "BT":
            if r.ttft_ms is None:
                r.ttft_ms = ms
                decoding += 1
                peak_decoding = max(peak_decoding, decoding)
                if admitted_before_first is None:
                    admitted_before_first = admitted
            digests[client].update(int(args[1]).to_bytes(4, "little"))
            r.count += 1
        elif kind == "BDONE":
            if int(args[1]) != r.count:
                raise RuntimeError(f"BDONE count differs from BT count for {client}")
            r.done_ms = ms
            r.output_sha256 = digests[client].hexdigest()
            r.finish = args[2] if args[2] in ("length", "stop", "cancel", "pool", "nonfinite") else "unexpected"
            if r.count:
                decoding -= 1
                r.decode_ms = float(args[3])
            if "read" in fields:
                r.read_ms = float(fields["read"])
            r.reused = int(fields["reused"])
            r.prompt_read = int(fields["prompt_read"])
            finished += 1
            if finished == len(batch):
                break
        if cancel is not None and cancel.stop_ms is None and cancel.admitted_ms is not None and cancel.done_ms is None:
            # Stop the decoder after its first BT, or a waiting follower mid-prefill.
            reading = 0 < leader.progress_tokens < len(leader.ids) and leader.ttft_ms is None
            if (cancel is leader and leader.count) or (cancel is not leader and reading):
                cancel.stop_ms = (time.monotonic() - start) * 1000
                stdin.write(f"BSTOP {cancel.client}\n")
                stdin.flush()

    errors = []
    if peak_admitted != len(batch):
        errors.append("logical admissions did not overlap")
    for r in batch:
        if r is cancel:
            if (r.stop_ms is None or r.done_ms < r.stop_ms or r.finish != "cancel"
                    or (r.count > 0) != (r is leader)):
                errors.append(f"{r.client}: did not cancel in the requested phase")
            if r is not leader and r.stop_ms is not None and leader.ttft_ms is not None and r.stop_ms >= leader.ttft_ms:
                errors.append("follower cancelled after the leader's first token")
            continue
        if not 0 < r.count <= r.max_new or not (r.finish == "stop" or
                                                (r.finish == "length" and r.count == r.max_new)):
            errors.append(f"{r.client}: unexpected finish or length")
        if r.reused != r.expected_reuse or r.prompt_read != len(r.ids) - r.expected_reuse:
            errors.append(f"{r.client}: expected {r.expected_reuse} reused, got {r.reused} + {r.prompt_read} read")
        if any(v is None or not math.isfinite(v) or v < 0 for v in (r.read_ms, r.decode_ms)):
            errors.append(f"{r.client}: missing or invalid timing")
    if len(batch) == 8 and admitted_before_first != 8:
        errors.append("not all eight clients admitted before first output")
    if len(batch) > 1 and all(not r.ckpt for r in batch) and peak_decoding < 2:
        errors.append("no overlapping token streams")
    total = sum(r.count for r in batch)
    return {"clients": len(batch), "peak_admitted": peak_admitted, "peak_decoding": peak_decoding,
            "admitted_before_first_bt": admitted_before_first, "wall_ms": ms, "tokens": total,
            "end_to_end_tps": total * 1000 / ms, "errors": errors}


def workloads(prefix):
    # No chat turn markers: the normal last-row checkpoint is exactly at 4096.
    esp = list(range(1000, 5096)) + [198]
    yield "esp_off", [Request(10, esp, cvec=0)], None
    yield "esp_on", [Request(11, esp)], None
    yield "esp_interleaved", [Request(12, esp, 4096, cvec=0), Request(13, esp, 4096)], None
    pin = list(range(6000, 6128))
    yield "pin_seed", [Request(20, pin + [31, 32, 33], pin=128)], None
    yield "pin_branch", [Request(21, pin + [41, 42, 43], 128, pin=128)], None
    short = prefix[-127:]
    decoder = Request(30, [30] + short, max_new=256)
    yield "cancel_active", [decoder, Request(31, [31] + short)], decoder
    private = list(range(7000, 11096))
    yield "no_publish", [Request(40, private + [40], ckpt=0), Request(41, private + [41])], None
    for size in (2, 4, 16):
        yield f"short_{size}", [Request(i, [i] + short, ckpt=0) for i in range(size * 100, size * 100 + size)], None
    # Reversing ESP gives the cancellation wave a cold leader without changing the document.
    for base, cvec in ((800, 1), (900, 0)):
        batch = [Request(base + i, prefix + [base + i, 198], 32768 if i else 0, cvec=cvec) for i in range(8)]
        if cvec:
            yield "shared_8", batch, None
            yield "hot", [Request(808, prefix + [808, 198], 32768)], None
        else:
            yield "cancel_follower_8", batch, batch[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("exe", "config", "prompt", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    try:
        cfg = json.loads(a.config.read_text())
        args = cfg["args"]
        if not isinstance(args, list) or "--serve" in args or not all(isinstance(x, str) for x in args):
            raise ValueError
        env = {**os.environ, **{k: str(v) for k, v in cfg.get("env", {}).items()}}
        cwd = Path(cfg["cwd"])
        prefix = prompt_ids(a.prompt)
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        parser.error("expected JSON with cwd, native args without --serve, optional env, and a 32768-ID prompt")
    a.out.mkdir(parents=True, exist_ok=True)
    results = {"passed": False, "waves": {}}
    path = a.out / "results.json"
    start = time.monotonic()
    name = "startup"
    try:
        # Neither engine diagnostics nor arbitrary INFO fields belong in the report.
        with subprocess.Popen([a.exe.resolve(), "--serve", *args], cwd=cwd, env=env, text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              encoding="utf-8", errors="replace") as proc:
            try:
                lines = events(proc.stdout)
                ready(lines)
                results["startup_ms"] = (time.monotonic() - start) * 1000
                for name, batch, cancel in workloads(prefix):
                    print(name, flush=True)
                    summary = results["waves"][name] = {}
                    try:
                        summary.update(wave(proc.stdin, lines, batch, cancel))
                    finally:
                        summary["requests"] = [r.result() for r in batch]
                    print(f"  {summary['end_to_end_tps']:.2f} tok/s end-to-end", *summary["errors"], flush=True)
                    path.write_text(json.dumps(results, indent=2))
                name = "shutdown"
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                if proc.wait(timeout=180):
                    raise RuntimeError("nonzero engine exit")
                results["passed"] = not any(s["errors"] for s in results["waves"].values())
            finally:
                if proc.poll() is None:
                    proc.kill()
    except (OSError, ValueError, IndexError, KeyError, OverflowError, RuntimeError, subprocess.TimeoutExpired) as exc:
        reason = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
        results["error"] = f"{name}: {reason}"
        print(results["error"])
    finally:
        path.write_text(json.dumps(results, indent=2))
    return 0 if results["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
