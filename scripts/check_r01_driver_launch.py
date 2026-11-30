"""F65a argument width, non-default-stream, asynchronous lifetime and launch cost screen (Triton)."""

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)

    import torch
    import triton
    import triton.language as tl
    from scripts.experiment_provenance import process_provenance

    @triton.jit
    def _transport_kernel(out_ptr, u, s, n):
        tl.store(out_ptr + 0, u.to(tl.uint64))
        tl.store(out_ptr + 1, s.to(tl.uint64))
        tl.store(out_ptr + 2, n.to(tl.uint64))
        tl.store(out_ptr + 3, tl.full((), 99, dtype=tl.uint64))

    output = torch.zeros(4, dtype=torch.uint64, device="cuda")
    u_val = 0xFFFF123456789ABC
    s_val = -123456789123
    n_val = -2147483647
    cases = []
    for stream in (torch.cuda.current_stream(), torch.cuda.Stream()):
        with torch.cuda.stream(stream):
            output.zero_()
            _transport_kernel[(1,)](output, u_val, s_val, n_val)
            other = torch.empty_like(output)
            _transport_kernel[(1,)](other, u_val, s_val, n_val)
        stream.synchronize()
        values = output.cpu().tolist()
        expected = [u_val, s_val % (1 << 64), n_val % (1 << 64), 99]
        cases.append(
            {
                "backend": "triton",
                "nondefault_stream": stream != torch.cuda.default_stream(),
                "passed": values == expected and torch.equal(output, other),
            }
        )

    times = []
    for repeat in range(4):
        torch.cuda.synchronize()
        began = time.perf_counter()
        for _ in range(3000):
            _transport_kernel[(1,)](output, u_val, s_val, n_val)
        dispatch = time.perf_counter() - began
        torch.cuda.synchronize()
        times.append({"repeat": repeat, "backend": "triton", "calls": 3000, "dispatch_us_per_call": dispatch * 1e6 / 3000})

    record = {
        "status": "passed" if all(c["passed"] for c in cases) else "failed",
        "cases": cases,
        "launch_cost": times,
        "scope": "Triton scalar transport, Torch current device/streams; not training throughput",
        "provenance": process_provenance(),
    }
    (a.output / "result.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": record["status"], "launch_cost": times}))
    if record["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
