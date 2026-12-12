"""Native decode benchmark protocol and timing, without a model or a GPU."""

import io
from unittest.mock import patch

import dynamic_batch_test as probe
import pytest

PREFIX = list(range(32768))
INFO = "INFO strata_v2=1 dynamic_kv_slots=1 batch_slots=2"


def mode(extra, trace=True):
    return probe.ready(probe.events([INFO + extra, "READY"]), decode=True, trace=trace)


def replay(engine, batch, text):
    # One timestamp per stdout frame, in milliseconds after submission.
    frames = [line.split(maxsplit=1) for line in text.strip().splitlines()]
    clock = [0, *(int(t) / 1000 for t, _ in frames)]
    with patch.object(probe.time, "monotonic", side_effect=clock):
        return probe.wave(io.StringIO(), probe.events([line for _, line in frames]), batch, mode=engine)


def test_cold_prompt_windows_repeat_across_runs_and_wrap_at_32k():
    warmup, run = probe._decode_workloads(PREFIX, clients=63, tokens=256, runs=1)
    assert warmup[0] == "warmup" and run[0] == "run_1"
    assert warmup[1][0].command() == run[1][0].command()
    assert run[1][0].command().startswith("BGEN 0 256 slot_read=1 temperature=0 seed=42 cvec=0 ckpt=0 pin=0 1024,")
    assert run[1][1].ids == PREFIX[1536:2048]
    assert run[1][61].ids == PREFIX[-512:]
    assert run[1][62].ids == PREFIX[:512]


THREE = """
1 BADM 0 1
2 BADM 1 1
3 BADM 2 1
4 BCAPACITY 3
5 POOL 12 0 0 4,4,4 0
10 BT 0 34
12 BT 0 35
15 BT 1 43
20 BT 2 55
21 BSTEP 6 0:2,1:1,2:3
30 BT 1 44
40 BT 0 36
41 BDONE 0 3 length 30 read=9 reused=0 prompt_read=512
50 BT 2 56
51 BDONE 2 2 stop 30 read=17 reused=0 prompt_read=512
70 BT 1 45
80 BDONE 1 3 length 55 read=13 reused=0 prompt_read=512
100 POOL 12 12 0 0,0,0 0
"""


def test_decode_excludes_early_output_and_first_tokens_but_counts_real_eos():
    engine = mode(" strata_v3=1 batch_rows=64 dynamic_prefix_cache=1")
    _, batch, _ = next(probe._decode_workloads(PREFIX, 3, 3, 1))
    s = replay(engine, batch, THREE)
    assert not s["errors"]
    assert s["capacity"] == 3 and s["pool_after"]["free"] == 12
    assert s["peak_step_clients"] == 3 and s["peak_step_rows"] == 6
    assert s["peak_step"] == {0: 2, 1: 1, 2: 3}
    assert s["tokens"] == 8 and s["bdone"] == 3 and batch[2].finish == "stop"
    assert s["wall_ms"] == 80 and s["end_to_end_tps"] == 100  # Excludes the final POOL wait.
    assert s["decode_tokens"] == 4 and s["decode_tps"] == 80  # (20, 70]
    assert s["overlap_tokens"] == 2 and s["overlap_tps"] == 100  # (20, 40]
    assert s["max_gap_ms"] == 40 and s["max_output_gap_ms"] == 20
    assert [r.max_gap_ms for r in batch] == [28, 40, 30]
    assert batch[1].ttft_ms == 15 and batch[1].first_token_id == 43


@pytest.mark.parametrize("step", ["", "21 BSTEP 6 0:4,1:2\n22 BSTEP 6 1:2,2:4\n"])
def test_three_overlapping_streams_do_not_prove_a_three_client_step(step):
    _, batch, _ = next(probe._decode_workloads(PREFIX, 3, 3, 1))
    s = replay(mode(" strata_v3=1 batch_rows=64"), batch, THREE.replace("21 BSTEP 6 0:2,1:1,2:3\n", step))
    assert s["peak_decoding"] == 3
    assert s["errors"] == ["no BSTEP with three distinct decoding clients"]


@pytest.mark.parametrize("replacement", [
    "19 BSTEP 6 0:2,1:1,2:3",  # No first BT for client 2 yet.
    "20 BT 2 55\n21 BSTEP 6 0:2,1:1,1:3",
    "20 BT 2 55\n21 BSTEP 5 0:2,1:1,2:3",
    "20 BT 2 55\n21 BPARK 1 512 1 43\n22 BSTEP 6 0:2,1:1,2:3",
])
def test_step_requires_live_distinct_decoders_and_consistent_row_counts(replacement):
    _, batch, _ = next(probe._decode_workloads(PREFIX, 3, 3, 1))
    text = THREE.replace("20 BT 2 55\n21 BSTEP 6 0:2,1:1,2:3", replacement)
    with pytest.raises(RuntimeError, match="invalid BSTEP"):
        replay(mode(" strata_v3=1 batch_rows=64"), batch, text)


@pytest.mark.parametrize("extra", ["", " strata_v3=1 batch_rows=64"])
def test_no_step_measurement_without_trace(extra):
    _, batch, _ = next(probe._decode_workloads(PREFIX, 3, 3, 1))
    text = THREE.replace("21 BSTEP 6 0:2,1:1,2:3\n", "").replace("4 BCAPACITY 3\n", "")
    s = replay(mode(extra, trace=False), batch, text)
    assert s["peak_step_clients"] is None and not s["errors"]


def test_v2_without_trace_or_prefix_cache_reports_parking_and_leaked_state():
    _, batch, _ = next(probe._decode_workloads(PREFIX, 1, 256, 1))
    s = replay(mode(""), batch, """
1 BADM 0 1
10 BT 0 89
11 BPARK 0 512 1 89
35 BRESUME 0 512 1 89 lane=1
40 BT 0 99
41 BDONE 0 2 stop 30 read=9
60 POOL 8 4 0 0,0 4
""")
    assert s["peak_step_clients"] is None
    assert s["bpark"] == s["bresume"] == 1 and batch[0].lanes == [1]
    assert s["max_gap_ms"] == 30 and s["decode_tokens"] == 1
    assert s["errors"] == ["KV pool not released after final BDONE"]
