#!/usr/bin/env python3
"""Exercise dynamic slots in one native --serve process (no tokenizer needed).

  python3 terminal/tools/dynamic_batch_test.py --exe ./strata --config run.json \
      --prompt 32k.ids --out results

run.json: cwd, args (native strings excluding --serve), optional env. Use a
fresh cache. The prompt is 32768 comma-separated token IDs, optionally prefixed
by GEN N [key=value ...]. The default V2 suite needs --batch 2 --prompt-cache 6
and an ESP vector. It reports submission-to-BDONE throughput, including queuing.

--decode [--clients 16 --tokens 256 --runs 3] runs the same uncached, greedy
512-token prompts once to warm up, then once per run. Set STRATA_V2=1 or
STRATA_V3=1 in env. With STRATA_V3_TRACE=1, at least three clients (if requested)
must decode in one BSTEP. Overlapping streams alone do not establish this.

In results.json, decode_tps counts BTs after the last first token through the
last BT. overlap_tps stops at the earliest last BT instead. Per-request gaps
are between successive BTs, including any time parked. EOS ends a stream early.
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
from collections import Counter
from dataclasses import dataclass, field
from itertools import pairwise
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


@dataclass
class _DecodeRequest(Request):
    first_token_id: int | None = None
    last_bt_ms: float | None = None
    max_gap_ms: float | None = None
    bpark: int = 0
    bpause: int = 0
    bresume: int = 0
    parked: bool = False


@dataclass
class _DecodeMode:
    capacity: int
    batch_rows: int | None
    trace: bool
    prefix_cache: bool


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


def ready(lines, decode=False, trace=False):
    info = {}
    for _, kind, _, fields in lines:
        if kind == "INFO":
            info.update(fields)
        elif kind == "READY":
            break
    for key in ("strata_v2", "dynamic_kv_slots"):
        if info.get(key) != "1":
            raise RuntimeError(f"missing INFO {key}=1")
    prefix_cache = info.get("dynamic_prefix_cache") == "1"
    if decode:
        rows = int(info["batch_rows"]) if info.get("strata_v3") == "1" else None
        if rows is not None and rows < 1:
            raise RuntimeError("invalid INFO batch_rows")
        return _DecodeMode(int(info["batch_slots"]), rows, trace and rows is not None, prefix_cache)
    if not prefix_cache:
        raise RuntimeError("missing INFO dynamic_prefix_cache=1")
    if info.get("batch_slots") != "2" or info.get("cvec", "0") == "0":
        raise RuntimeError("expected two physical slots and a loaded ESP control vector")


def _step(args, clients, mode):
    rows, participants = args
    step = {}
    for entry in participants.split(","):
        client, n = map(int, entry.split(":"))
        r = clients.get(client)
        if r is None or not r.count or r.parked or r.done_ms is not None or client in step or n < 1:
            raise RuntimeError(f"invalid BSTEP participant {client}")
        step[client] = n
    if mode.batch_rows is None or int(rows) > mode.batch_rows or int(rows) != sum(step.values()):
        raise RuntimeError("invalid BSTEP row count")
    if len(step) > mode.capacity:
        raise RuntimeError("BSTEP exceeds state capacity")
    return step


def _decode_summary(batch, times, pool, mode, steps, peak_step, peak_rows, errors):
    if (mode.trace or steps) and len(batch) >= 3 and len(peak_step) < 3:
        errors.append("no BSTEP with three distinct decoding clients")
    if pool is None:
        raise RuntimeError("missing POOL after final BDONE")
    total, free, main, slots, detached = pool
    held = list(map(int, slots.split(",")))
    if int(free) != int(total) or int(main) or any(held) or int(detached):
        errors.append("KV pool not released after final BDONE")
    summary = {
        "pool_after": {"total": int(total), "free": int(free), "main": int(main),
                       "slots": held, "detached": int(detached)},
        "capacity": mode.capacity, "bdone": len(batch),
        "bpark": sum(r.bpark for r in batch), "bpause": sum(r.bpause for r in batch),
        "bresume": sum(r.bresume for r in batch),
        "step_client_histogram": dict(steps), "peak_step_clients": len(peak_step) or None,
        "peak_step": peak_step, "peak_step_rows": peak_rows,
        "max_gap_ms": max((r.max_gap_ms for r in batch if r.max_gap_ms is not None), default=None),
        "max_output_gap_ms": max((b - a for a, b in pairwise(times)), default=None),
    }
    if all(r.count for r in batch):
        # Earlier streams can emit while other prompts are still being read.
        # Count only BTs inside each timed interval, never the requested limit.
        start = max(r.ttft_ms for r in batch)
        for name, end in (("decode", max(r.last_bt_ms for r in batch)),
                          ("overlap", min(r.last_bt_ms for r in batch))):
            duration = max(0, end - start)
            count = sum(start < t <= end for t in times)
            summary.update({name + "_start_ms": start, name + "_end_ms": end,
                            name + "_ms": duration, name + "_tokens": count,
                            name + "_tps": count * 1000 / duration if duration else None})
    return summary


def wave(stdin, lines, batch, cancel=None, *, mode=None):
    clients = {r.client: r for r in batch}
    digests = {i: hashlib.sha256() for i in clients}
    leader = batch[0]
    admitted = finished = decoding = peak_admitted = peak_decoding = 0
    admitted_before_first = None
    times = []
    steps = Counter()
    peak_step = {}
    peak_rows = pool = None
    payload = "".join(r.command() for r in batch)
    start = time.monotonic()
    stdin.write(payload)
    stdin.flush()
    for when, kind, args, fields in lines:
        if mode:
            if kind == "POOL" and finished == len(batch):
                pool = args
                break
            if kind == "BCAPACITY":
                capacity = int(args[0])
                if capacity <= mode.capacity:
                    raise RuntimeError("BCAPACITY did not grow")
                mode.capacity = capacity
                continue
            if kind == "BSTEP":
                step = _step(args, clients, mode)
                steps[len(step)] += 1
                if len(step) > len(peak_step):
                    peak_step = step
                peak_rows = max(peak_rows or 0, int(args[0]))
                continue
        if kind not in ("BADM", "BREBIND", "BPROGRESS", "BT", "BDONE") and not (
                mode and kind in ("BPARK", "BPAUSE", "BRESUME")):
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
        elif kind in ("BPARK", "BPAUSE"):
            r.parked = True
            if kind == "BPARK":
                r.bpark += 1
            else:
                r.bpause += 1
        elif kind in ("BREBIND", "BRESUME"):
            if mode:
                r.parked = False
            if kind == "BRESUME":
                r.bresume += 1
            if r.bound_ms is None:
                r.bound_ms = ms
            r.lanes.append(int(fields["lane"]))
        elif kind == "BPROGRESS":
            if r.first_progress_ms is None:
                r.first_progress_ms = ms
            r.progress_tokens = int(args[1])
        elif kind == "BT":
            if mode:
                if r.last_bt_ms is None:
                    r.first_token_id = int(args[1])
                else:
                    r.max_gap_ms = max(r.max_gap_ms or 0, ms - r.last_bt_ms)
                r.last_bt_ms = ms
                times.append(ms)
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
            if not mode or mode.prefix_cache or "reused" in fields or "prompt_read" in fields:
                r.reused = int(fields["reused"])
                r.prompt_read = int(fields["prompt_read"])
            finished += 1
            if finished == len(batch) and not mode:
                break
        if cancel is not None and cancel.stop_ms is None and cancel.admitted_ms is not None and cancel.done_ms is None:
            # Stop the decoder after its first BT, or a waiting follower mid-prefill.
            reading = 0 < leader.progress_tokens < len(leader.ids) and leader.ttft_ms is None
            if (cancel is leader and leader.count) or (cancel is not leader and reading):
                cancel.stop_ms = (time.monotonic() - start) * 1000
                stdin.write(f"BSTOP {cancel.client}\n")
                stdin.flush()

    errors = []
    if finished != len(batch):
        raise RuntimeError("missing BDONE")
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
        if (not mode or mode.prefix_cache or r.reused is not None) and (
                r.reused != r.expected_reuse or r.prompt_read != len(r.ids) - r.expected_reuse):
            errors.append(f"{r.client}: expected {r.expected_reuse} reused, got {r.reused} + {r.prompt_read} read")
        if any(v is None or not math.isfinite(v) or v < 0 for v in (r.read_ms, r.decode_ms)):
            errors.append(f"{r.client}: missing or invalid timing")
    if not mode and len(batch) == 8 and admitted_before_first != 8:
        errors.append("not all eight clients admitted before first output")
    if not mode and len(batch) > 1 and all(not r.ckpt for r in batch) and peak_decoding < 2:
        errors.append("no overlapping token streams")
    total = sum(r.count for r in batch)
    wall_ms = max(r.done_ms for r in batch)
    summary = {"clients": len(batch), "peak_admitted": peak_admitted, "peak_decoding": peak_decoding,
               "admitted_before_first_bt": admitted_before_first, "wall_ms": wall_ms, "tokens": total,
               "end_to_end_tps": total * 1000 / wall_ms, "errors": errors}
    if mode:
        summary.update(_decode_summary(batch, times, pool, mode, steps, peak_step, peak_rows, errors))
    return summary


def _decode_workloads(prefix, clients, tokens, runs):
    prompts = []
    for i in range(clients):
        offset = (1024 + i * 512) % len(prefix)
        prompts.append(prefix[offset:offset + 512])
    for run in range(runs + 1):
        batch = [_DecodeRequest(i, ids, cvec=0, ckpt=0, max_new=tokens) for i, ids in enumerate(prompts)]
        yield f"run_{run}" if run else "warmup", batch, None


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
    parser.add_argument("--decode", action="store_true")
    parser.add_argument("--clients", type=int, default=16)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--runs", type=int, default=3)
    a = parser.parse_args()
    if min(a.clients, a.tokens, a.runs) < 1:
        parser.error("--clients, --tokens and --runs must be positive")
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
                mode = ready(lines, a.decode, env.get("STRATA_V3_TRACE") == "1")
                results["startup_ms"] = (time.monotonic() - start) * 1000
                cases = workloads(prefix)
                if mode:
                    if env.get("STRATA_V3") == "1" and mode.batch_rows is None:
                        raise RuntimeError("missing INFO strata_v3=1")
                    results.update({"mode": "V3" if mode.batch_rows else "V2", "batch_slots": mode.capacity,
                                    "batch_rows": mode.batch_rows, "trace": mode.trace, "clients": a.clients,
                                    "tokens": a.tokens, "runs": a.runs})
                    cases = _decode_workloads(prefix, a.clients, a.tokens, a.runs)
                for name, batch, cancel in cases:
                    print(name, flush=True)
                    summary = results["waves"][name] = {}
                    try:
                        summary.update(wave(proc.stdin, lines, batch, cancel, mode=mode))
                    finally:
                        summary["requests"] = [r.result() for r in batch]
                    print(f"  {summary['end_to_end_tps']:.2f} tok/s end-to-end", *summary["errors"], flush=True)
                    if mode:
                        speed = summary.get("decode_tps")
                        print("  decode:", f"{speed:.2f} tok/s" if speed is not None else "n/a",
                              "peak BSTEP clients:", summary["peak_step_clients"], flush=True)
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
