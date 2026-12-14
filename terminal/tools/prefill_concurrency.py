#!/usr/bin/env python3
"""Compare V3 prefill policies on a fixed cold native --serve replay.

  python3 terminal/tools/prefill_concurrency.py --exe ./strata --config run.json \
      --prompt 32k.ids --out results

Use dynamic_batch_test.py's JSON (cwd, native args without --serve, optional
env) and 32768 comma-separated prompt IDs. Supply a V3 DFlash2 configuration
with --no-prefill-borrow and room for the concurrent prompts. Each case starts
a new engine. ckpt=0, distinct first tokens and a non-vocabulary EOS enforce
cold reads and fixed lengths. Sampling is greedy. Not a warm-cache benchmark.

prefill_tps: fresh long + late-short IDs / wall time from long burst to their
last first BT. decode_tps: starter BTs except each first / first to last BT
among starters, including stalls. TTFT is relative to each BGEN, not startup.
VRAM is sampled whole-device usage, not an allocator peak.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from dynamic_batch_test import Request, events, prompt_ids


def workload(ids, mixed, decode_ms, short_ms, tokens):
    # Frame the same corpus with a distinct first ID per logical client.
    for client in range(10):
        decoder = mixed and client < 3
        short = client == 9
        offset = (decode_ms if mixed and not decoder else 0) + (short_ms if short else 0)
        prompt = [1000 + client] + ids[1:128 if decoder or short else len(ids)]
        yield offset, Request(client, prompt, cvec=0, ckpt=0, max_new=tokens if decoder else 1)


def ready(lines, policy):
    info = {}
    for _, kind, _, fields in lines:
        if kind == "INFO":
            info.update(fields)
        elif kind == "READY":
            break
    if info.get("strata_v3") != "1" or info.get("prefill_policy") != policy:
        raise RuntimeError("expected V3 INFO prefill_policy=" + policy)
    return info


def replay(stdin, lines, plan, info):
    # events() drains stdout in its own thread, timestamping even while we
    # write large prompts. Serialize before t0; never wait for another BT.
    frames = [(offset, req.command()) for offset, req in plan]
    sent = []
    start = time.monotonic()
    for offset, command in frames:
        delay = start + offset / 1000 - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        sent.append((time.monotonic() - start) * 1000)
        stdin.write(command)
        stdin.flush()

    pending = {req.client: req for _, req in plan}
    times = [[] for _ in plan]
    hashes = [hashlib.sha256() for _ in plan]
    for when, kind, args, fields in lines:
        if kind not in ("BADM", "BT", "BDONE"):
            continue
        client = int(args[0])
        req = pending[client]
        ms = (when - start) * 1000
        if kind == "BADM":
            if req.admitted_ms is not None or args[1] != "1":
                raise RuntimeError(f"bad admission for {client}")
            req.admitted_ms = ms
        elif req.admitted_ms is None:
            raise RuntimeError(f"{kind} before BADM for {client}")
        elif kind == "BT":
            times[client].append(ms)
            hashes[client].update(int(args[1]).to_bytes(4, "little"))
        else:
            if int(args[1]) != len(times[client]) or args[2] != "length" or int(args[1]) != req.max_new:
                raise RuntimeError(f"client {client}: output not exactly {req.max_new} tokens")
            if info.get("dynamic_prefix_cache") == "1" or "reused" in fields:
                if int(fields["reused"]) or int(fields["prompt_read"]) != len(req.ids):
                    raise RuntimeError(f"client {client}: not a cold prompt")
            req.done_ms = ms
            del pending[client]
            if not pending:
                break
    if pending:
        raise RuntimeError("incomplete replay")

    requests = []
    for i, (offset, req) in enumerate(plan):
        bt = times[i]
        requests.append(dict(client=i, target_ms=offset, sent_ms=sent[i], admitted_ms=req.admitted_ms,
                             prompt_tokens=len(req.ids), tokens=len(bt), ttft_ms=bt[0] - sent[i],
                             done_ms=req.done_ms, max_gap_ms=max((b - a for a, b in zip(bt, bt[1:])), default=None),
                             output_sha256=hashes[i].hexdigest()))
    burst = next(i for i, (_, req) in enumerate(plan) if req.max_new == 1)
    prompts = sum(len(req.ids) for _, req in plan[burst:])
    prefill_ms = max(bt[0] for bt in times[burst:]) - sent[burst]
    result = dict(requests=requests, wall_ms=max(r["done_ms"] for r in requests),
                  prefill_tps=prompts * 1000 / prefill_ms, short_ttft_ms=requests[-1]["ttft_ms"],
                  decode_tps=None, errors=[])
    if sent[-1] >= min(bt[0] for bt in times[burst:-1]):
        result["errors"].append("short request did not precede all long first tokens")
    if burst:
        starters = times[:burst]
        if not all(bt[0] <= sent[burst] < bt[-1] for bt in starters):
            result["errors"].append("long burst missed active decoders; tune --decode-ms or --tokens")
        span = max(bt[-1] for bt in starters) - min(bt[0] for bt in starters)
        result["decode_tps"] = sum(len(bt) - 1 for bt in starters) * 1000 / span
    return result


@contextmanager
def vram(gpu, result):
    with tempfile.TemporaryFile() as samples:
        result["sampled_peak_mib"] = None
        try:
            proc = subprocess.Popen(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used",
                                     "--format=csv,noheader,nounits", "--loop-ms=100"],
                                    stdout=samples, stderr=subprocess.DEVNULL)
        except OSError:
            yield
            return
        try:
            yield
        finally:
            proc.terminate()
            proc.wait()
            samples.seek(0)
            result["sampled_peak_mib"] = max((int(x) for x in samples if x.strip().isdigit()), default=None)


def run(a, cfg, ids, mixed, policy):
    env = {**os.environ, **{k: str(v) for k, v in cfg.get("env", {}).items()},
           "STRATA_V3": "1", "STRATA_V3_PACK": "1", "STRATA_V3_PACK_SPEC": "1",
           "STRATA_TRACE": "1", "STRATA_PREFILL_POLICY": policy}
    cmd = [a.exe.resolve(), "--serve", *cfg["args"], "--eos-ids", "2147483647"]
    plan = list(workload(ids, mixed, a.decode_ms, a.short_ms, a.tokens))
    result = {}
    with tempfile.TemporaryFile() as trace, subprocess.Popen(
            cmd, cwd=cfg["cwd"], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=trace, text=True, encoding="utf-8", errors="replace") as proc:
        try:
            lines = events(proc.stdout)
            info = ready(lines, policy)
            result["engine"] = {k: info[k] for k in ("prefill_cap", "batch_rows", "batch_slots", "kv") if k in info}
            with vram(a.gpu, result):
                result.update(replay(proc.stdin, lines, plan, info))
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=180):
                raise RuntimeError("nonzero engine exit")
        finally:
            if proc.poll() is None:
                proc.kill()
        trace.seek(0)
        # Check the native path: concurrent client lifetimes alone do not
        # establish that the engine actually mixed prompt and decode rows.
        pattern = re.compile(rb"packed prefill: (\d+) readers, (\d+) prompt rows, (\d+) decode rows")
        steps = [tuple(map(int, m.groups())) for line in trace if (m := pattern.search(line))]
        result["packed_steps"] = len(steps)
        result["mixed_steps"] = sum(d > 0 for _, _, d in steps)
        result["peak_readers"] = max((r for r, _, _ in steps), default=0)
        result["peak_mixed_rows"] = max((p + d for _, p, d in steps if d), default=0)
        if not steps or (mixed and not result["mixed_steps"]):
            result["errors"].append("expected packed prefill path missing from engine trace")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("exe", "config", "prompt", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--decode-ms", type=int, default=1000, help="lead time for decoders")
    parser.add_argument("--short-ms", type=int, default=250, help="delay after long prompt burst")
    parser.add_argument("--tokens", type=int, default=1024, help="tokens per decoder")
    parser.add_argument("--gpu", type=int, default=0, help="physical nvidia-smi device index")
    a = parser.parse_args()
    cfg = json.loads(a.config.read_text())
    if a.tokens < 2 or min(a.decode_ms, a.short_ms) <= 0 or "--serve" in cfg["args"]:
        parser.error("use positive delays, at least two tokens and native args without --serve")
    ids = prompt_ids(a.prompt)
    a.out.mkdir(parents=True, exist_ok=True)
    report = {"passed": False, "gpu": a.gpu, "cases": {}}
    for name in ("pure", "mixed"):
        arms = report["cases"][name] = {}
        for policy in ("adaptive", "full", "packed"):
            print(f"{name}/{policy}", flush=True)
            try:
                arm = arms[policy] = run(a, cfg, ids, name == "mixed", policy)
                if arm["engine"] != arms["adaptive"]["engine"]:
                    arm["errors"].append("engine limits differ from adaptive")
                for ref, req in zip(arms["adaptive"]["requests"], arm["requests"]):
                    if ref["output_sha256"] != req["output_sha256"]:
                        arm["errors"].append(f"client {req['client']}: greedy output differs from adaptive")
                print(f"  {arm['wall_ms']:.1f} ms, prefill {arm['prefill_tps']:.1f} tok/s", *arm["errors"])
            except (RuntimeError, OSError, ValueError, KeyError, IndexError, subprocess.TimeoutExpired) as e:
                reason = str(e) if isinstance(e, RuntimeError) else type(e).__name__
                report["error"] = f"{name}/{policy}: {reason}"
                print(report["error"])
                return 1
            finally:
                (a.out / "results.json").write_text(json.dumps(report, indent=2))
    report["passed"] = not any(r["errors"] for arms in report["cases"].values() for r in arms.values())
    (a.out / "results.json").write_text(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
