from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import yaml


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Core ML model artifact & CI budget gate.")
    parser.add_argument("--policy", default="config/scaling_policy.yaml")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--recall", type=float, required=True)
    parser.add_argument("--fpr", type=float, required=True)
    parser.add_argument("--p95-latency-ms", type=float, required=True)
    args = parser.parse_args()

    start = time.perf_counter()
    policy = yaml.safe_load(Path(args.policy).read_text(encoding="utf-8"))
    gates = policy["acceptance_gates"]

    model_file = Path(args.model_path)
    if not model_file.exists():
        print(f"FAIL: Model file missing at {model_file}")
        return 1

    size_mb = model_file.stat().st_size / (1024 * 1024)
    elapsed_sec = time.perf_counter() - start

    checks = {
        "oom_recall_ok": args.recall >= float(gates["min_oom_recall"]),
        "fpr_ok": args.fpr <= float(gates["max_false_positive_rate"]),
        "p95_latency_ok": args.p95_latency_ms <= float(gates["max_p95_latency_ms"]),
        "artifact_size_ok": size_mb <= float(gates["max_artifact_size_mb"]),
        "ci_runtime_ok": elapsed_sec <= float(gates["max_ci_runtime_seconds"]),
    }

    report = {
        "model_path": str(model_file),
        "artifact_size_mb": round(size_mb, 3),
        "recall": args.recall,
        "fpr": args.fpr,
        "p95_latency_ms": args.p95_latency_ms,
        "gate_check_elapsed_sec": round(elapsed_sec, 4),
        "checks": checks,
        "passed": all(checks.values()),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
