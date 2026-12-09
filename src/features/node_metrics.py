from __future__ import annotations

import pandas as pd

FEATURE_COLUMNS = [
    "cpu_util_pct",
    "mem_rss_mb",
    "mem_limit_mb",
    "mem_util_ratio",
    "rss_delta_15s_mb",
    "page_cache_mb",
    "major_page_faults_rate",
    "pod_restart_count_1h",
]


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Build normalized container telemetry features across x86 and ARM64 nodes."""
    out = df.copy()
    out["mem_limit_mb"] = out["mem_limit_mb"].clip(lower=64.0)
    out["mem_util_ratio"] = (out["mem_rss_mb"] / out["mem_limit_mb"]).clip(0.0, 2.0)

    if "rss_delta_15s_mb" not in out.columns:
        out["rss_delta_15s_mb"] = out.groupby("pod_name")["mem_rss_mb"].diff().fillna(0.0)

    if "major_page_faults_rate" not in out.columns:
        out["major_page_faults_rate"] = 0.0

    if "pod_restart_count_1h" not in out.columns:
        out["pod_restart_count_1h"] = 0

    for col in FEATURE_COLUMNS:
        if col not in out.columns:
            out[col] = 0.0

    return out[FEATURE_COLUMNS + ["oom_spike_label"]] if "oom_spike_label" in out.columns else out[FEATURE_COLUMNS]
