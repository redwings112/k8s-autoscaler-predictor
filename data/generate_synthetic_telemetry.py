from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent


def make_split(seed: int, n_rows: int, arch: str, arm64_drift: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pods = [f"{arch}-worker-{i:02d}" for i in range(1, 21)]
    pod_col = rng.choice(pods, size=n_rows)

    mem_limit_mb = rng.choice([1024.0, 2048.0, 4096.0], size=n_rows, p=[0.25, 0.50, 0.25])
    base_ratio = rng.uniform(0.35, 0.78, size=n_rows)

    if arm64_drift:
        # ARM64 containers show sharper RSS bursts & page-fault pressure before OOM
        rss_delta_15s_mb = rng.normal(loc=42.0, scale=65.0, size=n_rows)
        major_page_faults_rate = rng.gamma(shape=2.2, scale=8.5, size=n_rows)
        page_cache_mb = mem_limit_mb * rng.uniform(0.05, 0.22, size=n_rows)
    else:
        rss_delta_15s_mb = rng.normal(loc=14.0, scale=35.0, size=n_rows)
        major_page_faults_rate = rng.gamma(shape=1.4, scale=4.0, size=n_rows)
        page_cache_mb = mem_limit_mb * rng.uniform(0.10, 0.30, size=n_rows)

    mem_rss_mb = np.clip(
        base_ratio * mem_limit_mb + np.maximum(rss_delta_15s_mb, -120.0),
        128.0,
        mem_limit_mb * 1.15,
    )
    mem_util_ratio = mem_rss_mb / mem_limit_mb
    cpu_util_pct = np.clip(
        25.0 + 55.0 * mem_util_ratio + rng.normal(0.0, 12.0, size=n_rows),
        1.0,
        100.0,
    )
    pod_restart_count_1h = rng.poisson(lam=0.35 if arm64_drift else 0.15, size=n_rows)

    spike_score = (
        (mem_util_ratio > 0.86).astype(int)
        + (rss_delta_15s_mb > 75.0).astype(int)
        + (major_page_faults_rate > 24.0).astype(int)
    )
    oom_spike_label = (spike_score >= 2).astype(int)

    return pd.DataFrame(
        {
            "pod_name": pod_col,
            "arch": arch,
            "cpu_util_pct": np.round(cpu_util_pct, 2),
            "mem_rss_mb": np.round(mem_rss_mb, 2),
            "mem_limit_mb": np.round(mem_limit_mb, 2),
            "mem_util_ratio": np.round(mem_util_ratio, 4),
            "rss_delta_15s_mb": np.round(rss_delta_15s_mb, 2),
            "page_cache_mb": np.round(page_cache_mb, 2),
            "major_page_faults_rate": np.round(major_page_faults_rate, 2),
            "pod_restart_count_1h": pod_restart_count_1h,
            "oom_spike_label": oom_spike_label,
        }
    )


def main() -> None:
    make_split(seed=101, n_rows=2000, arch="x86_64", arm64_drift=False).to_csv(
        DATA_DIR / "oct_x86_train.csv", index=False
    )
    make_split(seed=202, n_rows=1500, arch="arm64", arm64_drift=True).to_csv(
        DATA_DIR / "nov_arm64_train.csv", index=False
    )
    make_split(seed=303, n_rows=800, arch="arm64", arm64_drift=True).to_csv(
        DATA_DIR / "nov_arm64_eval.csv", index=False
    )
    print("Generated oct_x86_train.csv, nov_arm64_train.csv, and nov_arm64_eval.csv")


if __name__ == "__main__":
    main()
