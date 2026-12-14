"""Policy replay tests on protocol fixtures, not GPU throughput results."""
import io
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import prefill_concurrency as bench

IDS = list(range(32768))


def test_fixed_cold_workloads():
    for mixed in (False, True):
        plan = list(bench.workload(IDS, mixed, 1000, 250, 1024))
        assert [ms for ms, _ in plan] == ([0] * 3 + [1000] * 6 + [1250] if mixed else [0] * 9 + [250])
        assert len({r.ids[0] for _, r in plan}) == 10
        assert all("temperature=0 seed=42 cvec=0 ckpt=0" in r.command() for _, r in plan)
        assert [(len(r.ids), r.max_new) for _, r in plan] == (
            [(128, 1024)] * (3 if mixed else 0) + [(32768, 1)] * (6 if mixed else 9) + [(128, 1)])


def replay(*, policy="full", reused=0, length=2, first=10):
    plan = list(bench.workload(IDS, True, 100, 50, 2))
    def frames():
        yield 0, "INFO", [], dict(strata_v3="1", prefill_policy=policy, dynamic_prefix_cache="1")
        yield 0, "READY", [], {}
        for i, (ms, req) in enumerate(plan):
            yield ms / 1000, "BADM", [i, "1"], {}
            yield (first if i < 3 else 180 if i == 9 else 300) / 1000, "BT", [i, 11], {}
            if i < 3:
                yield .41, "BT", [i, 12], {}
            yield .42, "BDONE", [i, length if i < 3 else 1, "length"], dict(reused=reused, prompt_read=len(req.ids))
    clock = [0.0] + [ms / 1000 for ms, _ in plan for _ in range(2)]
    with patch.object(bench.time, "monotonic", side_effect=clock):
        lines = frames()
        info = bench.ready(lines, "full")
        return bench.replay(io.StringIO(), lines, plan, info)


def test_rates_exclude_decoder_prompts_and_first_tokens():
    r = replay()
    assert r["errors"] == []
    assert r["wall_ms"] == 420 and r["short_ttft_ms"] == 30
    assert r["requests"][0]["max_gap_ms"] == 400
    assert r["prefill_tps"] == (32768 * 6 + 128) / .2
    assert r["decode_tps"] == 3 / .4
    assert "missed active decoders" in replay(first=101)["errors"][0]


@pytest.mark.parametrize("kwargs", [dict(policy="adaptive"), dict(reused=5), dict(length=1)])
def test_wrong_policy_warm_cache_and_short_output_rejected(kwargs):
    with pytest.raises(RuntimeError):
        replay(**kwargs)


# The fake reads the same large BGEN lines and replies over real OS pipes.
FAKE = """
import os, sys
policy = os.environ["STRATA_PREFILL_POLICY"]
assert sys.argv[1:] == ["--serve", "--eos-ids", "2147483647"]
print("INFO strata_v3=1 prefill_policy=" + policy)
print("READY", flush=True)
decoders = []
for i in range(10):
    cmd, client, n, *rest = input().split()
    assert cmd == "BGEN" and int(client) == i
    print("BADM", i, 1)
    if int(n) == 2:
        decoders.append(i)
        print("BT", i, 11, flush=True)
print("strata trace: packed prefill: 1 readers, 2040 prompt rows, %d decode rows, 25.0 ms" %
      len(decoders), file=sys.stderr)
for i in range(10):
    print("BT", i, 19 if os.getenv("TEST_DRIFT") == "yes" and policy == "packed" and i == 9 else 13)
    print("BDONE", i, 2 if i in decoders else 1, "length", 0, flush=True)
assert input() == "QUIT"
"""


@pytest.mark.parametrize("drift", [True, False])
def test_cli_restarts_every_arm_and_flags_greedy_drift(tmp_path, monkeypatch, drift):
    monkeypatch.setenv("TEST_DRIFT", "yes" if drift else "no")
    prompt = tmp_path / "prompt.ids"
    prompt.write_text(",".join(map(str, IDS)))
    config = tmp_path / "run.json"
    config.write_text(json.dumps({"args": [], "cwd": str(tmp_path)}))
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    popen = subprocess.Popen

    def launch(cmd, **kwargs):
        if cmd[0] == "nvidia-smi":
            raise FileNotFoundError
        assert cmd[0] == Path(sys.executable).resolve()
        return popen([sys.executable, str(fake), *cmd[1:]], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(sys, "argv", ["bench", "--config", str(config), "--exe", sys.executable,
                                     "--prompt", str(prompt), "--out", str(tmp_path),
                                     "--decode-ms", "100", "--short-ms", "25", "--tokens", "2"])
    assert bench.main() == int(drift)
    report = json.loads((tmp_path / "results.json").read_text())
    assert report["passed"] == (not drift) and "error" not in report
    for name in ("pure", "mixed"):
        arms = report["cases"][name]
        assert list(arms) == ["adaptive", "full", "packed"]
        assert not arms["adaptive"]["errors"] and not arms["full"]["errors"]
        assert arms["packed"]["errors"] == (["client 9: greedy output differs from adaptive"] if drift else [])
        assert arms["packed"]["sampled_peak_mib"] is None
        assert arms["packed"]["mixed_steps"] == int(name == "mixed")
