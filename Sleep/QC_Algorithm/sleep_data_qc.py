"""批量评估睡眠戒指 ACC/PPG 数据质量，配置由同目录 qc_config.json 提供。

依赖：Python 标准库、NumPy、SciPy。配置文件采用 JSON，无需 PyYAML。
运行：python sleep_data_qc.py
或：python sleep_data_qc.py --config C:\\QC算法\\qc_config.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import skew


# ======================== 配置读取与通用工具 ========================
def load_config(path: Path) -> dict[str, Any]:
    """读取 JSON 配置，并提前检查输入/输出根目录是否为绝对路径。"""
    with path.open("r", encoding="utf-8-sig") as f:
        content = f.read()
    # 支持 JSONC 风格的 // 行内注释；只删除字符串外的注释，避免误伤 URL 等文本。
    content = _strip_json_line_comments(content)
    cfg = json.loads(content)
    for key in ("input_root", "report_output_dir"):
        value = cfg["paths"][key]
        if not Path(value).is_absolute():
            raise ValueError(f"配置 paths.{key} 必须是绝对路径：{value}")
    return cfg


def _strip_json_line_comments(content: str) -> str:
    """移除字符串外的 // 注释，同时保留换行和字符串中的斜杠。"""
    output: list[str] = []
    in_string = False
    escaped = False
    in_comment = False
    i = 0
    while i < len(content):
        char = content[i]
        # 注释只在当前行有效；保留换行，方便 JSON 报错行号仍对应原配置文件。
        if in_comment:
            if char in "\r\n":
                in_comment = False
                output.append(char)
            i += 1
            continue
        if in_string:
            output.append(char)
            # JSON 字符串里的反斜杠会转义后一个字符，避免把转义引号认成字符串结尾。
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            i += 1
            continue
        if char == '"':
            in_string = True
            output.append(char)
            i += 1
            continue
        if char == "/" and i + 1 < len(content) and content[i + 1] == "/":
            in_comment = True
            i += 2
            continue
        output.append(char)
        i += 1
    return "".join(output)


def _number(value: Any) -> float:
    """将 CSV 单元格转换为有限浮点数；空值、非数字和无穷值统一作为 NaN。"""
    if value is None or str(value).strip() == "":
        return math.nan
    try:
        x = float(value)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def _time_ms(value: Any, unit: str) -> float:
    """解析数值 Unix 时间戳或 ISO 日期时间；无时区文本按上海本地时间解释。"""
    if value is None or str(value).strip() == "":
        return math.nan
    s = str(value).strip()
    try:
        n = float(s)
        if unit == "unix_seconds":
            return n * 1000.0
        if unit == "unix_milliseconds":
            return n
        raise ValueError(f"不支持的 timestamp_unit：{unit}")
    except ValueError as numeric_error:
        if "不支持的 timestamp_unit" in str(numeric_error):
            raise
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            # MATLAB 脚本将无时区日期文本直接解释为 Asia/Shanghai 本地时间。
            from zoneinfo import ZoneInfo
            dt = dt.replace(tzinfo=ZoneInfo("Asia/Shanghai"))
        return dt.timestamp() * 1000.0
    except (ValueError, OverflowError):
        return math.nan


def _fill_linear_nearest(x: np.ndarray) -> np.ndarray:
    """线性填补中间缺失段，并用最近的有效端点补齐首尾缺失值。"""
    x = np.asarray(x, dtype=float).copy()
    good = np.isfinite(x)
    if not good.any():
        return x
    if good.all():
        return x
    indices = np.arange(len(x))
    x[~good] = np.interp(indices[~good], indices[good], x[good])
    return x


def _window_starts(n: int, win: int, step: int) -> range:
    """生成完整滑窗的起点；不补造末尾不足一个窗口的片段。"""
    if win <= 0 or step <= 0 or n < win:
        return range(0)
    return range(0, n - win + 1, step)


def _mad(x: np.ndarray) -> float:
    """计算未乘正态分布换算系数的 MAD：median(|x - median(x)|)。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return math.nan
    med = np.median(x)
    return float(np.median(np.abs(x - med)))


def _label(value: float, excellent: float, usable: float, attention: float,
           direction: str = "below", labels: tuple[str, str, str, str] | None = None) -> str:
    """按四档阈值给单项指标分级；direction 指明指标越低还是越高越好。"""
    labels = labels or ("优秀", "可用", "需关注", "不建议")
    if not np.isfinite(value):
        return "无效"
    if direction == "below":
        return labels[0] if value < excellent else labels[1] if value < usable else labels[2] if value < attention else labels[3]
    return labels[0] if value > excellent else labels[1] if value > usable else labels[2] if value > attention else labels[3]


def _score_label(value: float, excellent_min: float, usable_min: float, attention_min: float) -> str:
    """综合分数越高越好；阈值按 MATLAB 中的 >= 规则判断。"""
    if not np.isfinite(value):
        return "无效"
    if value >= excellent_min:
        return "优秀"
    if value >= usable_min:
        return "可用"
    if value >= attention_min:
        return "需关注"
    return "不建议训练"


def _resolve_column(header: list[str], name: str,
                    aliases: dict[str, list[str]]) -> int | None:
    """在表头中查找标准列名或别名，返回列索引；找不到返回 None。"""
    if name in header:
        return header.index(name)
    for alias in aliases.get(name, []):
        if alias in header:
            return header.index(alias)
    return None


def _read_subject(folder: Path, cfg: dict[str, Any]) -> tuple[dict[str, np.ndarray], list[Path]]:
    """读取一个被试目录中的 CSV，并合并为按采样列存放的数组字典。"""
    icfg = cfg["input"]
    pattern = icfg["file_pattern"]
    files = sorted(folder.glob(pattern))
    if not files:
        raise FileNotFoundError(f"目录中没有匹配 {pattern} 的 CSV 文件：{folder}")

    time_col = icfg["timestamp_column"]
    acc_cols = list(icfg["acc_columns"])
    ppg_cols = list(icfg["ppg_channels"])
    aliases = icfg.get("column_aliases", {})
    rows: list[list[float]] = []
    skipped_files: list[str] = []
    timestamp_warnings: list[str] = []
    for file in files:
        try:
            with file.open("r", encoding=icfg.get("encoding", "utf-8-sig"), newline="") as f:
                # CSV 行数可能很大，使用列表和预计算列索引，避免 DictReader 为每行创建字典。
                reader = csv.reader(f, delimiter=icfg.get("delimiter", ","))
                header = next(reader, None)
                time_index = _resolve_column(header, time_col, aliases) if header else None
                if time_index is None:
                    candidates = [time_col, *aliases.get(time_col, [])]
                    actual = ", ".join(header[:8]) if header else "空表头"
                    raise ValueError(
                        f"缺少时间列 {time_col}（可识别: {', '.join(candidates)}）；实际表头: {actual}"
                    )
                # 加速度/PPG 列同样支持别名；缺失列先填 NaN，由完整性报告暴露。
                required_cols = [*acc_cols, *ppg_cols]
                signal_indices = [_resolve_column(header, col, aliases) for col in required_cols]
                file_valid_timestamps: list[float] = []
                for fields in reader:
                    # 某些 CSV 行可能被截断；缺列按 NaN 处理，时间戳缺失的行会被丢弃。
                    raw_time = fields[time_index] if time_index < len(fields) else None
                    row = [_time_ms(raw_time, icfg.get("timestamp_unit", "unix_milliseconds"))]
                    row.extend(_number(fields[idx]) if idx is not None and idx < len(fields) else math.nan
                               for idx in signal_indices)
                    if np.isfinite(row[0]):
                        rows.append(row)
                        file_valid_timestamps.append(row[0])
                # 检查单个 CSV 的有效时间戳日期，识别设备时间回退到默认日期的情况。
                if file_valid_timestamps:
                    from zoneinfo import ZoneInfo
                    tz = ZoneInfo("Asia/Shanghai")
                    file_dates = set()
                    for ts in file_valid_timestamps:
                        try:
                            file_dates.add(datetime.fromtimestamp(ts / 1000.0, tz).strftime("%Y-%m-%d"))
                        except (OSError, OverflowError, ValueError):
                            # 1970-01-01 00:00 本地时间在 Windows 上是负 Unix 时间，无法 fromtimestamp。
                            file_dates.add("异常时间戳")
                    abnormal_dates = sorted(
                        date_text for date_text in file_dates
                        if date_text[:4] != "2026"
                    )
                    if abnormal_dates:
                        preview = "、".join(abnormal_dates[:5])
                        more = f" 等 {len(abnormal_dates)} 个日期" if len(abnormal_dates) > 5 else ""
                        warning = f"{file.name} 中时间戳有问题，检测到非 2026 年日期：{preview}{more}"
                        timestamp_warnings.append(warning)
                        print(f"[时间戳警告] {warning}", flush=True)
        except Exception as exc:
            # 单个文件读取失败时记录原因并继续处理其余文件，避免整组数据被跳过。
            skipped_files.append(f"{file.name}: {exc}")
    if not rows:
        detail = "；".join(skipped_files[:5]) if skipped_files else "没有可读数据行"
        more = f"（共 {len(skipped_files)} 个文件读取失败）" if len(skipped_files) > 5 else ""
        raise ValueError(f"没有读到包含有效时间戳的数据行。{detail}{more}")

    matrix = np.asarray(rows, dtype=float)
    if cfg["data_integrity"].get("sort_rows_by_timestamp", True):
        # 稳定排序保留相同时间戳行之间原有的先后顺序。
        matrix = matrix[np.argsort(matrix[:, 0], kind="stable")]
    out = {time_col: matrix[:, 0]}
    for i, col in enumerate([*acc_cols, *ppg_cols], start=1):
        out[col] = matrix[:, i]
    out["_skipped_files"] = np.asarray(skipped_files, dtype=object)
    out["_timestamp_warnings"] = np.asarray(timestamp_warnings, dtype=object)
    return out, files


def _gcd_of_counts(counts: np.ndarray) -> int:
    """计算每秒点数的最大公约数，用于推断整包采样点数（如 5 点/包）。"""
    result = 0
    for value in np.unique(counts):
        result = math.gcd(result, int(value))
        if result == 1:
            return 1
    return result


def _time_filter(t_ms: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """保留最大连续时间簇（间隔 > session_gap_hours 视为另一段），再做中位窗口清洗。

    这样既能排除 1970/2106 等损坏时间戳，也能排除夜间记录中夹带的少量“孤立片段”，
    避免它们把 8 小时主记录拉成 20 小时、并造成完整度虚低。
    """
    dcfg = cfg["data_integrity"]
    t = np.asarray(t_ms, dtype=float)
    good = np.isfinite(t)
    stats = {
        "excluded_count": 0,
        "excluded_min_ms": math.nan,
        "excluded_max_ms": math.nan,
        "session_count": 0,
        "main_session_rows": int(good.sum()),
        "main_session_start_ms": math.nan,
        "main_session_end_ms": math.nan,
        "total_rows": int(len(t)),
    }
    if not good.any():
        return good.copy(), stats

    idx = np.flatnonzero(good)
    order = idx[np.argsort(t[idx], kind="stable")]
    sorted_t = t[order]
    gap_h = float(dcfg.get("session_gap_hours", 2.0))
    gaps = np.diff(sorted_t) / 1000.0 / 3600.0
    breaks = np.flatnonzero(gaps > gap_h)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, len(sorted_t) - 1]
    sizes = ends - starts + 1
    main_i = int(np.argmax(sizes))
    main_start, main_end = int(starts[main_i]), int(ends[main_i])

    mask = np.zeros(len(t), dtype=bool)
    mask[order[main_start:main_end + 1]] = True

    # 二级保险：主簇内若仍夹有极端年份，按中位时间窗口排除。
    main_t = t[mask]
    center = float(np.median(main_t))
    window_ms = float(dcfg.get("timestamp_valid_window_hours", 36.0)) * 3600.0 * 1000.0
    mask &= np.abs(t - center) <= window_ms

    excluded = good & ~mask
    stats.update({
        "excluded_count": int(excluded.sum()),
        "excluded_min_ms": float(np.min(t[excluded])) if excluded.any() else math.nan,
        "excluded_max_ms": float(np.max(t[excluded])) if excluded.any() else math.nan,
        "session_count": int(len(starts)),
        "main_session_rows": int(sizes[main_i]),
        "main_session_start_ms": float(sorted_t[main_start]),
        "main_session_end_ms": float(sorted_t[main_end]),
    })
    return mask, stats


def analyze_integrity(data: dict[str, np.ndarray], cfg: dict[str, Any]) -> dict[str, Any]:
    """统计总体完整度、分组有效采样率、逐秒点数稳定性、时长和长时间戳间隔。"""
    icfg = cfg["input"]
    dcfg = cfg["data_integrity"]
    t_ms_all = np.asarray(data[icfg["timestamp_column"]], dtype=float)
    good_t = np.isfinite(t_ms_all)

    # 先保留最大连续时间簇（排除孤立片段），再按中位窗口排除极端年份。
    valid_time_mask, time_stats = _time_filter(t_ms_all, cfg)
    excluded_count = int(time_stats["excluded_count"])
    excluded_min_ms = time_stats["excluded_min_ms"]
    excluded_max_ms = time_stats["excluded_max_ms"]

    t_ms = t_ms_all[valid_time_mask]
    sec = np.floor(t_ms / 1000.0).astype(np.int64)
    if not len(sec):
        raise ValueError("没有有效时间戳。")
    origin = int(sec.min())
    rel = sec - origin
    total_seconds = int(rel.max()) + 1
    sample_rate = float(icfg["sample_rate_hz"])
    nominal_count = max(1, int(round(sample_rate)))
    # 硬上限：异常跨度（如 1970→2106）会让 bincount 分配几十 GB，必须提前拦截。
    max_span_sec = int(float(dcfg.get("max_analysis_span_hours", 72.0)) * 3600.0)
    if max_span_sec > 0 and total_seconds > max_span_sec:
        raise ValueError(
            f"有效时间跨度 {total_seconds / 3600:.1f} 小时超过上限 "
            f"{max_span_sec / 3600:.1f} 小时；请检查时间戳或调大 "
            "data_integrity.max_analysis_span_hours。"
        )
    total_counts = np.bincount(rel, minlength=total_seconds)
    completeness = len(t_ms) / (sample_rate * total_seconds) * 100.0 if sample_rate > 0 else math.nan
    duration_sec = float(t_ms.max() - t_ms.min()) / 1000.0
    data_duration_sec = len(t_ms) / sample_rate if sample_rate > 0 else math.nan
    total_rows = int(len(t_ms_all))
    excluded_pct = excluded_count / total_rows * 100.0 if total_rows else 0.0
    outlier_warn_pct = float(dcfg.get("timestamp_outlier_warning_pct", 1.0))
    outlier_reject_pct = float(dcfg.get("timestamp_outlier_reject_pct", 20.0))
    timestamp_outlier_ok = bool(excluded_pct <= outlier_reject_pct)
    timestamp_outlier_warning = bool(excluded_pct > outlier_warn_pct)

    # 逐秒点数稳定性：时间戳只有秒级时，仍可据此发现整包丢点或突发补包。
    tolerance = float(dcfg.get("per_second_count_tolerance_fraction", 0.10))
    lower_count = nominal_count * (1.0 - tolerance)
    upper_count = nominal_count * (1.0 + tolerance)
    empty_seconds = int(np.sum(total_counts == 0))
    nonzero_seconds = int(np.sum(total_counts > 0))
    exact_seconds = int(np.sum(total_counts == nominal_count))
    within_seconds = int(np.sum((total_counts >= lower_count) & (total_counts <= upper_count)))
    non_nominal_seconds = int(total_seconds - within_seconds)
    non_nominal_ratio = non_nominal_seconds / total_seconds * 100.0 if total_seconds else math.nan
    exact_ratio = exact_seconds / total_seconds * 100.0 if total_seconds else math.nan
    within_ratio = within_seconds / total_seconds * 100.0 if total_seconds else math.nan
    non_nominal_limit = float(dcfg.get("non_nominal_seconds_warning_pct", 10.0))
    non_nominal_ok = bool(np.isfinite(non_nominal_ratio) and non_nominal_ratio <= non_nominal_limit)

    # 每秒点数分布按出现秒数从多到少排列，报告只展示前若干项。
    values, frequencies = np.unique(total_counts, return_counts=True)
    order = np.argsort(frequencies)[::-1]
    top_n = int(cfg["report"].get("show_count_distribution_top", 5))
    distribution = [
        {"count": int(values[i]), "seconds": int(frequencies[i]),
         "pct": float(frequencies[i] / total_seconds * 100.0) if total_seconds else math.nan}
        for i in order[:top_n]
    ]
    if len(values) > top_n:
        shown_seconds = sum(item["seconds"] for item in distribution)
        remaining_seconds = int(total_seconds - shown_seconds)
        distribution.append({
            "count": -1,
            "seconds": remaining_seconds,
            "pct": float(remaining_seconds / total_seconds * 100.0) if total_seconds else math.nan,
        })

    expected_total = sample_rate * total_seconds if sample_rate > 0 else math.nan
    missing_samples = max(0.0, expected_total - len(t_ms)) if np.isfinite(expected_total) else math.nan
    missing_pct = missing_samples / expected_total * 100.0 if expected_total and np.isfinite(expected_total) else math.nan

    # 整包结构可由每秒点数的最大公约数推断；至少出现两种点数且公约数明显小于标称值时才采用。
    packet_samples = _gcd_of_counts(total_counts)
    if len(values) < 2 or packet_samples <= 1 or packet_samples > nominal_count / 2:
        packet_samples = 0
    estimated_missing_packets = missing_samples / packet_samples if packet_samples > 1 else math.nan

    longest_empty_run = 0
    current_empty_run = 0
    for count in total_counts:
        if count == 0:
            current_empty_run += 1
            longest_empty_run = max(longest_empty_run, current_empty_run)
        else:
            current_empty_run = 0

    unique_times = np.unique(t_ms)
    if len(unique_times) > 1:
        positive_diffs = np.diff(unique_times)
        positive_diffs = positive_diffs[positive_diffs > 0]
        timestamp_resolution_ms = float(np.min(positive_diffs)) if len(positive_diffs) else math.nan
    else:
        timestamp_resolution_ms = math.nan

    group_cols = {"ACC": list(icfg["acc_columns"]), "PPG": list(icfg["ppg_channels"])}
    groups: dict[str, Any] = {}
    row_indices = np.flatnonzero(valid_time_mask)
    expected_names = set(data)
    for group_name, columns in group_cols.items():
        # 一个传感器组仅当该组所有轴/通道在该行都有有限值时才算有效样本。
        present = [c for c in columns if c in expected_names]
        if not present or len(present) != len(columns):
            valid = np.zeros(len(t_ms_all), dtype=bool)
        else:
            valid = np.ones(len(t_ms_all), dtype=bool)
            for col in columns:
                values_arr = data.get(col)
                if values_arr is None:
                    valid[:] = False
                    break
                valid &= np.isfinite(values_arr)
        valid_obs = valid[row_indices]
        valid_counts = np.bincount(rel[valid_obs], minlength=total_seconds)
        nan_counts = np.bincount(rel[~valid_obs], minlength=total_seconds)
        nonzero = valid_counts[valid_counts > 0]
        fs_valid = float(np.mean(nonzero)) if len(nonzero) else math.nan
        loss = np.zeros(total_seconds, dtype=float)
        has_rows = total_counts > 0
        loss[has_rows] = nan_counts[has_rows] / total_counts[has_rows] * 100.0
        invalid_ratio = float(np.sum(loss > dcfg["per_second_missing_rate_limit_pct"]) / total_seconds * 100.0)
        fs_ok = np.isfinite(fs_valid) and abs(fs_valid - sample_rate) / sample_rate <= dcfg["sampling_rate_tolerance_fraction"]
        missing_ok = invalid_ratio <= dcfg["per_second_missing_rate_limit_pct"]
        valid_total = int(np.sum(valid_counts))
        group_completeness = valid_total / (sample_rate * total_seconds) * 100.0 if sample_rate > 0 else math.nan
        nan_percent = {
            col: float(np.sum(~np.isfinite(data[col][valid_time_mask])) / len(t_ms) * 100.0) if col in data else 100.0
            for col in columns
        }
        groups[group_name] = {
            "fs_valid": fs_valid,
            "invalid_ratio": invalid_ratio,
            "sample_completeness": group_completeness,
            "missing_pct": 100.0 - group_completeness if np.isfinite(group_completeness) else math.nan,
            "fs_is_valid": bool(fs_ok),
            "nan_is_valid": bool(missing_ok),
            "is_valid": bool(fs_ok and missing_ok),
            "nan_percent": nan_percent,
        }

    gaps = np.diff(t_ms) / 1000.0
    # 间隔告警只报告超过配置阈值的相邻有效时间戳，不在此处插值或补样。
    gap_positions = np.flatnonzero(gaps > dcfg["timestamp_gap_warning_sec"])
    gap_examples = []
    for i in gap_positions[: cfg["report"].get("show_max_gap_examples", 10)]:
        gap_examples.append((float(t_ms[i]), float(t_ms[i + 1]), float(gaps[i])))

    enforce_non_nominal = bool(dcfg.get("enforce_non_nominal_seconds", False))
    minimum_completeness = float(dcfg.get("minimum_completeness_pct", 95.0))
    completeness_ok = bool(np.isfinite(completeness) and completeness >= minimum_completeness)
    groups_valid = all(g["is_valid"] for g in groups.values())
    integrity_valid = (groups_valid and completeness_ok and timestamp_outlier_ok and
                       (non_nominal_ok or not enforce_non_nominal))
    return {
        "sample_completeness": completeness,
        "completeness_ok": completeness_ok,
        "minimum_completeness_pct": minimum_completeness,
        "analysis_start_ms": float(t_ms.min()),
        "analysis_end_ms": float(t_ms.max()),
        "duration_sec": duration_sec,
        "duration_hours": duration_sec / 3600.0,
        "data_duration_sec": data_duration_sec,
        "data_duration_hours": data_duration_sec / 3600.0,
        "total_rows": total_rows,
        "valid_rows": int(len(t_ms)),
        "excluded_timestamp_rows": excluded_count,
        "excluded_timestamp_pct": excluded_pct,
        "excluded_timestamp_min_ms": excluded_min_ms,
        "excluded_timestamp_max_ms": excluded_max_ms,
        "timestamp_outlier_ok": timestamp_outlier_ok,
        "timestamp_outlier_warning": timestamp_outlier_warning,
        "timestamp_outlier_warn_pct": outlier_warn_pct,
        "timestamp_outlier_reject_pct": outlier_reject_pct,
        "session_count": time_stats["session_count"],
        "main_session_rows": time_stats["main_session_rows"],
        "main_session_start_ms": time_stats["main_session_start_ms"],
        "main_session_end_ms": time_stats["main_session_end_ms"],
        "total_seconds": total_seconds,
        "sample_rate_hz": sample_rate,
        "nominal_count": nominal_count,
        "groups": groups,
        "gap_count": int(len(gap_positions)),
        "gap_examples": gap_examples,
        "timestamp_resolution_ms": timestamp_resolution_ms,
        "per_second": {
            "nominal_count": nominal_count,
            "total_seconds": total_seconds,
            "nonzero_seconds": nonzero_seconds,
            "empty_seconds": empty_seconds,
            "longest_empty_run_sec": int(longest_empty_run),
            "exact_seconds": exact_seconds,
            "exact_ratio_pct": exact_ratio,
            "within_tolerance_seconds": within_seconds,
            "within_tolerance_ratio_pct": within_ratio,
            "tolerance_pct": tolerance * 100.0,
            "non_nominal_seconds": non_nominal_seconds,
            "non_nominal_ratio_pct": non_nominal_ratio,
            "non_nominal_limit_pct": non_nominal_limit,
            "non_nominal_is_ok": non_nominal_ok,
            "distribution": distribution,
            "estimated_missing_samples": missing_samples,
            "estimated_missing_pct": missing_pct,
            "packet_samples": packet_samples,
            "estimated_missing_packets": estimated_missing_packets,
        },
        "is_valid": integrity_valid,
    }


def _local_median_mad(d: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """逐点截断窗口中位数/MAD；分块向量化以避免大信号占用过多内存。"""
    # 完整窗口分块计算以控制内存；首尾窗口按 MATLAB 的截断窗口方式单独处理。
    from numpy.lib.stride_tricks import sliding_window_view
    n = len(d)
    half = window // 2
    med = np.empty(n, dtype=float)
    mad = np.empty(n, dtype=float)
    left_end = min(half, n)
    for i in range(left_end):
        v = d[max(0, i - half):min(n, i + half + 1)]
        med[i] = np.median(v)
        mad[i] = np.median(np.abs(v - med[i]))
    right_start = max(left_end, n - half)
    for i in range(right_start, n):
        v = d[max(0, i - half):min(n, i + half + 1)]
        med[i] = np.median(v)
        mad[i] = np.median(np.abs(v - med[i]))
    if n >= window:
        view = sliding_window_view(d, window)
        start = half
        stop = n - half
        # 放大批块减少 Python 循环次数；限制块大小，避免大数据集产生过大的临时数组。
        chunk = 32768
        for lo in range(0, len(view), chunk):
            hi = min(len(view), lo + chunk)
            w = view[lo:hi]
            m = np.median(w, axis=1)
            dev = np.median(np.abs(w - m[:, None]), axis=1)
            indices = np.arange(lo, hi) + start
            keep = indices < stop
            med[indices[keep]] = m[keep]
            mad[indices[keep]] = dev[keep]
    return med, mad


def ppg_spikes(ppg: np.ndarray, fs: float, cfg: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
    """用局部 MAD 与全局分位阈值联合识别尖峰，并插值生成去尖峰信号。"""
    p = cfg["ppg"]["spike"]
    x = _fill_linear_nearest(ppg)
    n = len(x)
    if n < 2 or not np.isfinite(x).any():
        return {"spike_rate": math.nan, "evaluation": "无效"}, np.zeros(n, dtype=bool)
    d = np.diff(x)
    win = max(1, int(round(p["local_window_sec"] * fs)))
    if win % 2 == 0:
        win += 1
    local_med, local_mad = _local_median_mad(d, win)
    local = np.abs(d - local_med) > p["local_mad_multiplier"] * np.maximum(local_mad, p["local_mad_floor"])
    global_thresh = float(np.percentile(np.abs(d - np.median(d)), p["global_percentile"]))
    # 局部条件可抓相邻变化异常，全局条件抑制局部波动较大但并非极端的点。
    local &= np.abs(d - np.median(d)) > global_thresh
    spike_idx = np.r_[False, local]
    rate = float(np.sum(spike_idx) / n * 100.0)
    evaluation = _label(rate, p["excellent_below_pct"], p["normal_below_pct"], p["attention_below_pct"],
                        labels=("优秀", "正常", "需关注", "质量差"))
    x_no_spike = x.copy()
    x_no_spike[spike_idx] = np.nan
    return {"spike_rate": rate, "evaluation": evaluation}, _fill_linear_nearest(x_no_spike)


def _windows(x: np.ndarray, win: int, step: int):
    """按配置的窗口长度和步长依次返回 (起始采样点, 窗口数据)。"""
    for start in _window_starts(len(x), win, step):
        yield start, x[start:start + win]


def ppg_baseline(ppg: np.ndarray, fs: float, cfg: dict[str, Any]) -> dict[str, Any]:
    """每个滑窗裁剪极端幅值后取均值，分别估计渐变漂移和直流阶跃。"""
    p = cfg["ppg"]["baseline_drift"]
    wcfg = cfg["windows"]
    win, step = int(round(wcfg["window_sec"] * fs)), int(round(wcfg["step_sec"] * fs))
    levels = []
    for _, seg in _windows(ppg, win, step):
        seg = seg[np.isfinite(seg)]
        if len(seg) < p["minimum_samples_per_window"]:
            levels.append(math.nan)
            continue
        lo, hi = np.percentile(seg, [p["trim_lower_percentile"], p["trim_upper_percentile"]])
        trimmed = seg[(seg >= lo) & (seg <= hi)]
        levels.append(float(np.mean(trimmed)) if len(trimmed) else math.nan)
    valid = np.asarray(levels, dtype=float)
    valid = valid[np.isfinite(valid)]
    if len(valid) < p["minimum_valid_windows"]:
        return {"drift_ratio_pct": math.nan, "gradual_drift_pct": math.nan,
                "max_step_pct": math.nan, "step_total_pct": math.nan,
                "step_count": 0, "drift_type": "无效",
                "evaluation": "无效", "step_evaluation": "无效"}

    mean_level = float(np.mean(valid))
    eps = np.finfo(float).eps
    index = np.arange(1, len(valid) + 1, dtype=float)
    slope = float(np.polyfit(index, valid, 1)[0])
    # 总漂移幅度按斜率×有效窗口数估计，并除以信号平均基线形成百分比。
    drift = abs(slope * len(valid)) / (mean_level + eps) * 100.0

    # 用短时窗内的最大变化检测直流阶跃/AGC 切换；扣除该变化后再拟合渐变漂移。
    step_min_pct = float(p.get("step_min_pct", 2.0))
    step_window_sec = float(p.get("step_window_sec", wcfg["window_sec"]))
    step_window = max(1, int(round(step_window_sec / wcfg["step_sec"])))
    step_window = min(step_window, max(1, len(valid) - 1))
    if len(valid) > step_window:
        short_changes = valid[step_window:] - valid[:-step_window]
        max_index = int(np.argmax(np.abs(short_changes)))
        max_change = float(short_changes[max_index])
        short_change_pct = abs(max_change) / (mean_level + eps) * 100.0
        # 只有阶跃前后的电平持续改变才算直流阶跃；短暂运动造成的瞬时起伏不计。
        pre_level = float(np.median(valid[max(0, max_index - step_window):max_index + 1]))
        post_start = min(len(valid), max_index + 4 * step_window)
        post_end = min(len(valid), max_index + 6 * step_window + 1)
        if post_start < len(valid):
            post_level = float(np.median(valid[post_start:post_end]))
            persistent_step = abs(post_level - pre_level) / (mean_level + eps) * 100.0
            step_count = 1 if (persistent_step >= step_min_pct and short_change_pct >= step_min_pct) else 0
            max_step = persistent_step if step_count else 0.0
        else:
            # 距文件末尾太近，无法确认阶跃是否持续，只保留渐变漂移结果。
            step_count = 0
            max_step = 0.0
        step_total = max_step
        corrected = valid.copy()
        if step_count:
            corrected[max_index + step_window:] -= max_change
        gradual = abs(float(np.polyfit(index, corrected, 1)[0]) * len(valid)) / (mean_level + eps) * 100.0
    else:
        max_step = 0.0
        step_total = 0.0
        step_count = 0
        gradual = drift

    if step_count and (max_step >= gradual or max_step >= p.get("step_normal_below_pct", 5.0)):
        drift_type = "阶跃型"
    elif gradual >= p["excellent_below_pct"]:
        drift_type = "渐变型"
    else:
        drift_type = "稳定"

    drift_eval = _label(drift, p["excellent_below_pct"], p["normal_below_pct"],
                        p["attention_below_pct"], labels=("优秀", "正常", "需关注", "异常"))
    if drift_type == "阶跃型":
        step_eval = _label(max_step, p.get("step_excellent_below_pct", 2.0),
                           p.get("step_normal_below_pct", 5.0),
                           p.get("step_attention_below_pct", 10.0),
                           labels=("优秀", "正常", "需关注", "异常"))
    else:
        step_eval = ""
    return {"drift_ratio_pct": drift, "gradual_drift_pct": gradual,
            "max_step_pct": max_step, "step_total_pct": step_total,
            "step_count": step_count, "drift_type": drift_type,
            "evaluation": drift_eval, "step_evaluation": step_eval}


def _bandpass(x: np.ndarray, fs: float, low: float, high: float, order: int) -> np.ndarray:
    """设计 Butterworth 带通滤波器并采用零相位 filtfilt，避免相位延迟。"""
    if not (0 < low < high < fs / 2):
        raise ValueError(f"带通截止频率必须满足 0 < {low} < {high} < Nyquist({fs/2})")
    b, a = butter(order, [low, high], btype="bandpass", fs=fs)
    return filtfilt(b, a, x)


def _matlab_findpeaks(x: np.ndarray, minimum_distance: int) -> np.ndarray:
    """近似 MATLAB findpeaks(y,'MinPeakDistance',d) 并返回零基索引。

    MATLAB 对平顶峰选最左点；SciPy 默认选平台中点。距离约束按峰高
    从高到低逐个保留，并抑制其 d 范围内较低的候选峰，最后按时间排序。
    等高峰优先保留较早者，避免依赖不稳定的排序顺序。
    """
    values = np.asarray(x, dtype=float)
    n = len(values)
    if n < 3 or not np.isfinite(values).all():
        return np.array([], dtype=int)

    # SciPy 在底层快速定位局部峰，并返回平台左右边界；使用 left_edges
    # 将平顶峰索引改成 MATLAB 采用的平台最左点，平滑信号上与普通局部峰一致。
    _, properties = find_peaks(values, plateau_size=(1, None))
    candidates = properties.get("left_edges", np.array([], dtype=int))
    if not len(candidates):
        return np.array([], dtype=int)
    distance = max(1, int(minimum_distance))
    # MATLAB 的 MinPeakDistance 以最高峰优先；相同高度时较早峰先选。
    # 旧实现会把每个候选峰与全部已保留峰逐一比较，整夜信号上退化为 O(P²)。
    # 这里按峰高排序后，仅用二分查找定位距离范围内的候选并局部屏蔽，
    # 将全夜筛选降到 O(P log P + 局部邻域数量)，同时保留原筛选规则。
    priority = np.argsort(-values[candidates], kind="stable")
    active = np.ones(len(candidates), dtype=bool)
    kept: list[int] = []
    for pos in priority:
        if not active[pos]:
            continue
        idx = int(candidates[pos])
        kept.append(idx)
        # 与原逻辑一致：距离小于 minimum_distance 的峰被抑制；等于阈值可保留。
        left = np.searchsorted(candidates, idx - distance + 1, side="left")
        right = np.searchsorted(candidates, idx + distance, side="left")
        active[left:right] = False
    return np.asarray(sorted(kept), dtype=int)


def _peak_train_score(peaks: np.ndarray, fs: float) -> float:
    """评价一组峰是否像规则心搏：有效 IBI 比例越高、变异越小，分数越高。"""
    if len(peaks) < 3:
        return -1e9
    ibi = np.diff(peaks) / fs
    valid = (ibi >= 0.4) & (ibi <= 1.5)  # 40–150 bpm
    if valid.sum() < 3:
        return -1e9
    values = ibi[valid]
    cv = float(np.std(values) / (np.mean(values) + 1e-9))
    return float(valid.mean() - cv)


def _best_polarity_peaks(signal: np.ndarray, fs: float, distance: int) -> np.ndarray:
    """同时尝试正/反极性，选 IBI 更规整的一组峰。

    PPG 的 skew 符号会随传感器、滤波和波形形态变化，不能稳定判断“尖峰朝上”；
    直接用 IBI 质量选极性更可靠，也能避免把重搏波/负向峰当成心搏。
    """
    positive = _matlab_findpeaks(signal, distance)
    negative = _matlab_findpeaks(-signal, distance)
    if _peak_train_score(negative, fs) > _peak_train_score(positive, fs):
        return negative
    return positive


def ppg_pulse_detection(ppg: np.ndarray, fs: float, cfg: dict[str, Any]) -> dict[str, Any]:
    """按 30 秒滑窗计算有效心搏时间占比，并用整段信号生成全局 IBI。

    检测率心率范围沿用 MATLAB 的严格边界（40 < HR < 150）；全局 IBI
    后续另按 40–120 bpm 的含边界范围判定异常，不混用这两个口径。
    """
    p, wcfg = cfg["ppg"]["pulse_detection"], cfg["windows"]
    win, step = int(round(wcfg["window_sec"] * fs)), int(round(wcfg["step_sec"] * fs))
    detection = []
    try:
        starts = _window_starts(len(ppg), win, step)
        if len(starts):
            # 每个 epoch 仍独立做 filtfilt，保持 MATLAB 分窗滤波边界语义；
            # 只把多个小滤波调用合并为按行批处理，减少 SciPy/Python 调用开销。
            window_view = np.lib.stride_tricks.sliding_window_view(_fill_linear_nearest(ppg), win)[::step]
            b, a = butter(p["filter_order"], [p["filter_low_hz"], p["filter_high_hz"]],
                          btype="bandpass", fs=fs)
            filtered_windows = filtfilt(b, a, window_view, axis=1)
        else:
            filtered_windows = np.empty((0, win), dtype=float)
        distance = max(1, int(round(fs * p["minimum_peak_distance_sec"])))
        for filt in filtered_windows:
            if p.get("polarity_selection", True):
                peaks = _best_polarity_peaks(filt, fs, distance)
            else:
                if np.isfinite(skew(filt, bias=False)) and skew(filt, bias=False) < 0:
                    filt = -filt
                peaks = _matlab_findpeaks(filt, distance)
            if len(peaks) < 2:
                detection.append(0.0)
                continue
            ibi = np.diff(peaks) / fs
            hr = 60.0 / ibi
            valid = ibi[(hr > p["valid_hr_min_bpm_exclusive"]) & (hr < p["valid_hr_max_bpm_exclusive"])]
            detection.append(min(float(np.sum(valid) / wcfg["window_sec"] * 100.0), 100.0))
        if len(ppg) >= win:
            filled = _fill_linear_nearest(ppg)
            global_filt = _bandpass(filled, fs, p["filter_low_hz"], p["filter_high_hz"], p["filter_order"])
            if p.get("polarity_selection", True):
                locs = _best_polarity_peaks(global_filt, fs, distance)
            else:
                if np.isfinite(skew(global_filt, bias=False)) and skew(global_filt, bias=False) < 0:
                    global_filt = -global_filt
                locs = _matlab_findpeaks(global_filt, distance)
            global_ibi = np.diff(locs) / fs
        else:
            global_ibi = np.array([], dtype=float)
    except (ValueError, FloatingPointError):
        return {"mean_detection_rate": math.nan, "detection_sequence": np.array([]),
                "global_ibi": np.array([]), "evaluation": "无效"}
    mean_rate = float(np.mean(detection)) if detection else math.nan
    return {"mean_detection_rate": mean_rate, "detection_sequence": np.asarray(detection),
            "global_ibi": global_ibi,
            "evaluation": _label(mean_rate, p["excellent_above_pct"], p["usable_above_pct"],
                                 p["attention_above_pct"], direction="above")}


def _moving_nanmedian(x: np.ndarray, width: int) -> np.ndarray:
    """居中滑动中位数；边界窗口截短，NaN 不参与统计，对齐 MATLAB omitnan。"""
    half = width // 2
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        part = x[max(0, i - half):min(len(x), i + half + 1)]
        part = part[np.isfinite(part)]
        if len(part):
            out[i] = np.median(part)
    return out


def ppg_ibi_anomaly(ibi: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    """按全局 HR 合法性和 5/11 搏局部中位数偏差计算异常 IBI 比例。

    此处保留 MATLAB 原判据：相对偏差 >50%，或相对偏差 >25% 且绝对偏差
    >0.15 秒；全局无效 HR 也计入异常分子，分母仍是全部 IBI 数量。
    """
    p = cfg["ppg"]["ibi_anomaly"]
    if not len(ibi):
        return {"bad_rate": math.nan, "evaluation": "无效", "clean_ibi": np.array([])}
    ibi = np.asarray(ibi, dtype=float)
    hr = np.divide(60.0, ibi, out=np.full_like(ibi, np.nan), where=ibi > 0)
    valid = (hr >= p["global_hr_min_bpm"]) & (hr <= p["global_hr_max_bpm"])
    cleaned = ibi.copy()
    cleaned[~valid] = np.nan
    med_short = _moving_nanmedian(cleaned, p["short_median_window_beats"])
    med_long = _moving_nanmedian(cleaned, p["long_median_window_beats"])
    med = (med_short + med_long) / 2.0
    abs_dev = np.abs(cleaned - med)
    rel_dev = abs_dev / (med + np.finfo(float).eps)
    bad = ((rel_dev > p["relative_deviation_limit"]) |
           ((rel_dev > p["relative_deviation_with_absolute_limit"]) &
            (abs_dev > p["absolute_deviation_limit_sec"])) | ~valid)
    bad_rate = float(np.sum(bad) / len(ibi) * 100.0)
    clean = ibi.copy()
    clean[bad] = np.nan
    return {"bad_rate": bad_rate, "clean_ibi": clean,
            "evaluation": _label(bad_rate, p["excellent_below_pct"], p["usable_below_pct"], p["attention_below_pct"])}


def ppg_periodicity(ppg: np.ndarray, fs: float, cfg: dict[str, Any]) -> dict[str, Any]:
    """计算每窗主脉搏频率附近的功率占目标频带总功率比例（PPI）。"""
    p, wcfg = cfg["ppg"]["periodicity"], cfg["windows"]
    win, step = int(round(wcfg["window_sec"] * fs)), int(round(wcfg["step_sec"] * fs))
    values = []
    if len(ppg) < win:
        return {"mean_ppi": math.nan, "evaluation": "无效", "sequence": np.array([])}
    hamming = np.hamming(win)
    for _, seg in _windows(ppg, win, step):
        seg = _fill_linear_nearest(seg)
        seg = (seg - np.mean(seg)) * hamming
        # 单边功率谱；非直流和 Nyquist 频点乘 2 补回负频率能量。
        spectrum = np.abs(np.fft.rfft(seg)) ** 2
        if len(spectrum) > 2:
            spectrum[1:-1] *= 2.0
        freq = np.fft.rfftfreq(win, d=1.0 / fs)
        band = (freq >= p["band_low_hz"]) & (freq <= p["band_high_hz"])
        pb, fb = spectrum[band], freq[band]
        if not len(pb) or np.sum(pb) == 0:
            values.append(0.0)
            continue
        f_peak = fb[int(np.argmax(pb))]
        peak_band = (fb >= f_peak - p["peak_neighborhood_half_width_hz"]) & (fb <= f_peak + p["peak_neighborhood_half_width_hz"])
        values.append(float(np.sum(pb[peak_band]) / np.sum(pb) * 100.0))
    mean_ppi = float(np.mean(values)) if values else math.nan
    return {"mean_ppi": mean_ppi, "sequence": np.asarray(values),
            "evaluation": _label(mean_ppi, p["excellent_above_pct"], p["usable_above_pct"],
                                 p["attention_above_pct"], direction="above")}


def ppg_dc_snr(ppg: np.ndarray, fs: float, cfg: dict[str, Any]) -> dict[str, Any]:
    """估计 PPG 直流分量与固定物理噪声带 RMS 的比值，并转成 dB。"""
    p = cfg["ppg"]["dc_snr"]
    x = np.asarray(ppg, dtype=float)
    x = x[np.isfinite(x)]
    invalid = {"snr_db": math.nan, "dc_val": math.nan, "noise_val": math.nan,
               "noise_band_low_hz": math.nan, "noise_band_high_hz": math.nan,
               "evaluation": "无效"}
    if len(x) < fs * p["minimum_samples_sec"] or fs <= 1.0:
        return invalid
    k = int(p["median_filter_width_samples"])
    if k % 2 == 0:
        k += 1
    half = k // 2
    if len(x) < k:
        return invalid
    padded = np.pad(x, (half, half), mode="edge")
    med = np.median(np.lib.stride_tricks.sliding_window_view(padded, k), axis=1)
    try:
        b, a = butter(p["filter_order"], p["dc_lowpass_hz"], btype="lowpass", fs=fs)
        low = filtfilt(b, a, med)
        dc = float(np.median(low))
        max_freq = fs / 2 * p["nyquist_fraction_limit"]
        if "noise_band_low_hz" in p and "noise_band_high_hz" in p:
            # 固定物理频带，保证 25Hz / 50Hz 固件之间 DC-SNR 可直接比较。
            high_f = float(p["noise_band_low_hz"])
            high_w = float(p["noise_band_high_hz"]) - high_f
            if high_f <= 0 or high_w <= 0:
                return invalid
            if high_f + high_w > max_freq:
                # 频带超出 Nyquist 限制时按比例收缩，但保持低频端点尽量不变。
                high_w = min(high_w, max_freq * 0.4)
                high_f = min(high_f, max_freq - high_w)
                if high_f <= 0 or high_w <= 0:
                    return invalid
        else:
            # 兼容旧配置：按 Nyquist 比例选择高频噪声带。
            high_f = min(p["noise_band_base_low_hz"], max_freq * 0.6)
            high_w = min(p["noise_band_base_width_hz"], max_freq * 0.4)
            if high_f + high_w > max_freq:
                high_f, high_w = max_freq * 0.5, max_freq * 0.4
        bn, an = butter(p["filter_order"], [high_f, high_f + high_w], btype="bandpass", fs=fs)
        noise_sig = filtfilt(bn, an, x)
    except ValueError:
        return invalid
    win = max(1, int(round((fs / high_f) * p["noise_window_cycles"])))
    # 把完整噪声窗整理成二维数组一次性计算 RMS，避免逐窗 Python 循环。
    complete_windows = len(noise_sig) // win
    if complete_windows:
        blocks = noise_sig[:complete_windows * win].reshape(complete_windows, win)
        rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    else:
        rms = np.array([], dtype=float)
    noise = float(np.median(rms)) if len(rms) else math.nan
    # 振幅比使用 20*log10；dc/noise 非正或噪声无效时不输出伪造的分数。
    snr = 20.0 * math.log10(dc / noise) if dc > 0 and noise > 0 and np.isfinite(noise) else math.nan
    ev = _label(snr, p["excellent_above_db"], p["usable_above_db"], p["attention_above_db"], direction="above")
    return {"snr_db": snr, "dc_val": dc, "noise_val": noise,
            "noise_band_low_hz": high_f, "noise_band_high_hz": high_f + high_w,
            "evaluation": ev}


def ppg_quality(ppg: np.ndarray, fs: float, channel: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """计算单个 PPG 通道的各项质量指标，并按权重和惩罚项汇总得分。"""
    score_cfg = cfg["ppg"]["score"]
    spike, clean = ppg_spikes(ppg, fs, cfg)
    baseline = ppg_baseline(clean, fs, cfg)
    pulse = ppg_pulse_detection(clean, fs, cfg)
    ibi = ppg_ibi_anomaly(pulse["global_ibi"], cfg)
    periodicity = ppg_periodicity(clean, fs, cfg)
    snr = ppg_dc_snr(clean, fs, cfg)
    snr_score = max(0.0, min(100.0, (snr["snr_db"] - score_cfg["snr_score_floor_db"]) /
                             (score_cfg["snr_score_full_db"] - score_cfg["snr_score_floor_db"]) * 100.0)) if np.isfinite(snr["snr_db"]) else 0.0
    # 基础分由检测率、PPI、SNR 映射分构成；IBI、尖峰和漂移作为扣分项。
    base = (np.nan_to_num(pulse["mean_detection_rate"], nan=0.0) * score_cfg["detection_rate_weight"] +
            np.nan_to_num(periodicity["mean_ppi"], nan=0.0) * score_cfg["periodicity_weight"] +
            snr_score * score_cfg["snr_weight"])
    penalty = (np.nan_to_num(ibi["bad_rate"], nan=0.0) * score_cfg["ibi_anomaly_penalty_per_pct"] +
               np.nan_to_num(spike["spike_rate"], nan=0.0) * score_cfg["spike_penalty_per_pct"] +
               np.nan_to_num(baseline["drift_ratio_pct"], nan=0.0) * score_cfg["baseline_drift_penalty_per_pct"])
    quality_score = float(np.clip(base - penalty, 0.0, 100.0))
    result = {"channel": channel, "spike": spike, "baseline": baseline, "pulse": pulse,
              "ibi": ibi, "periodicity": periodicity, "snr": snr,
              "quality_score": quality_score,
              "overall_eval": _score_label(quality_score, score_cfg["excellent_min_score"],
                                           score_cfg["usable_min_score"], score_cfg["attention_min_score"])}
    return result


def _median_filter_truncated(x: np.ndarray, width: int) -> np.ndarray:
    """中值滤波，边界窗口截短，对应 MATLAB medfilt1(...,'truncate')。"""
    # 完整窗口用向量化中值运算；边界处只取信号范围内的样本，不做零填充。
    from numpy.lib.stride_tricks import sliding_window_view
    width = max(1, int(width))
    if width % 2 == 0:
        width += 1
    if width == 1 or len(x) < 2:
        return x.copy()
    half = width // 2
    out = np.empty_like(x)
    edge = min(half, len(x))
    for i in range(edge):
        out[i] = np.median(x[:min(len(x), i + half + 1)])
        out[len(x) - 1 - i] = np.median(x[max(0, len(x) - 2 - i - half + 1):])
    if len(x) >= width:
        view = sliding_window_view(x, width)
        centers = np.arange(len(view)) + half
        out[centers] = np.median(view, axis=1)
    else:
        # 短于滤波窗时，逐点使用被信号边界截断的有效窗口。
        for i in range(edge, len(x) - edge):
            out[i] = np.median(x[max(0, i - half):min(len(x), i + half + 1)])
    return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """将布尔掩码中的连续 True 区间转换为闭区间起止索引。"""
    if not len(mask):
        return []
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def acc_quality(time_ms: np.ndarray, axes: list[np.ndarray], fs: float, cfg: dict[str, Any]) -> dict[str, Any]:
    """计算 ACC 平线、运动伪影和动态活动指标，并生成 ACC 综合分。"""
    acfg = cfg["acc"]
    x, y, z = [_fill_linear_nearest(a) for a in axes]
    # 原始幅值用于冻结/平线判定；中值滤波幅值用于运动和动态活动统计。
    raw_magnitude = np.sqrt(x*x + y*y + z*z)
    median_width = acfg["preprocess"]["median_filter_width_samples"]
    xf, yf, zf = [_median_filter_truncated(a, median_width) for a in (x, y, z)]
    magnitude = np.sqrt(xf*xf + yf*yf + zf*zf)
    n = len(magnitude)

    flat_cfg = acfg["flatline"]
    diff = np.abs(np.diff(raw_magnitude))
    # 相邻幅值变化小于阈值的连续区段视作平线，仅累计达到最短时长的区段。
    is_flat = np.r_[False, diff < flat_cfg["magnitude_difference_threshold"]]
    flat_runs = [(s, e, (e - s + 1) / fs) for s, e in _runs(is_flat)]
    flat_durations = np.asarray([d for _, _, d in flat_runs if d >= flat_cfg["minimum_flat_duration_sec"]])
    total_time = n / fs if fs > 0 else math.nan
    flat_ratio = float(np.sum(flat_durations) / total_time * 100.0) if total_time > 0 else math.nan
    max_flat = float(np.max(flat_durations)) if len(flat_durations) else 0.0
    top3_durations = [0.0, 0.0, 0.0]
    top3_counts = [0, 0, 0]
    top3_ratios = [0.0, 0.0, 0.0]
    if len(flat_durations):
        # 报告最长三种持续时长及其出现次数；相同长度的区段合并统计。
        rounded, counts = np.unique(np.round(flat_durations, 2), return_counts=True)
        order = np.argsort(rounded)[::-1][:3]
        for j, k in enumerate(order):
            top3_durations[j] = float(rounded[k])
            top3_counts[j] = int(counts[k])
            top3_ratios[j] = float(rounded[k] * counts[k] / total_time * 100.0)
    flat_eval = "异常(严重冻结)" if max_flat > flat_cfg["severe_freeze_duration_sec"] else \
                "需关注(长时间静止)" if max_flat > flat_cfg["warning_duration_sec"] else "正常"
    flat = {"top3_durations": top3_durations, "top3_counts": top3_counts,
            "top3_ratios": top3_ratios, "max_flat_duration_sec": max_flat,
            "total_count": int(len(flat_durations)), "total_ratio": flat_ratio, "eval_str": flat_eval}

    wcfg = cfg["windows"]
    win, step = int(round(wcfg["window_sec"] * fs)), int(round(wcfg["step_sec"] * fs))
    motion = acfg["motion_artifact"]
    motion_stds = np.asarray([np.std(seg, ddof=1) for _, seg in _windows(magnitude, win, step)])
    if len(motion_stds):
        med_std = float(np.median(motion_stds))
        mad_std = _mad(motion_stds)
        # 运动阈值取“中位数+MAD倍数”和“中位数倍数下限”两者中的较大值。
        motion_threshold = max(med_std + motion["threshold_median_mad_multiplier"] * mad_std,
                               med_std * motion["threshold_median_floor_multiplier"])
        motion_mask = motion_stds > motion_threshold
        motion_rate = float(np.sum(motion_mask) / len(motion_stds) * 100.0)
        motion_eval = _label(motion_rate, motion["excellent_below_pct"], motion["normal_below_pct"],
                             motion["attention_below_pct"], labels=("优秀", "正常", "需关注", "异常"))
    else:
        motion_threshold, motion_mask, motion_rate, motion_eval = math.nan, np.array([], dtype=bool), math.nan, "无效"
    motion_result = {"motion_artifact_rate": motion_rate, "motion_std_sequence": motion_stds,
                     "is_motion_sequence": motion_mask, "motion_threshold": motion_threshold,
                     "eval_str": motion_eval}

    dyn = acfg["dynamic_activity"]
    # 加速度原始量纲按 adc_per_g 换算成 g，再统计每窗标准差与 MAD。
    mag_g = magnitude / dyn["adc_per_g"]
    dyn_stds, dyn_mads = [], []
    for _, seg in _windows(mag_g, win, step):
        dyn_stds.append(float(np.std(seg, ddof=1)))
        dyn_mads.append(_mad(seg))
    dyn_stds, dyn_mads = np.asarray(dyn_stds), np.asarray(dyn_mads)
    high = (dyn_stds > dyn["std_threshold_g"]) | (dyn_mads > dyn["mad_threshold_g"])
    # 任一波动量超过阈值，该窗口即视为存在有效动态活动。
    high_rate = float(np.sum(high) / len(high) * 100.0) if len(high) else math.nan
    if not np.isfinite(high_rate):
        dyn_eval = "无效"
    elif high_rate < dyn["too_static_below_pct"]:
        dyn_eval = "过静(疑似未佩戴)"
    elif high_rate < dyn["normal_below_pct"]:
        dyn_eval = "正常"
    elif high_rate < dyn["high_activity_below_pct"]:
        dyn_eval = "活动偏多"
    else:
        dyn_eval = "异常(极度躁动/松动)"
    dynamic = {"high_activity_rate": high_rate, "std_sequence": dyn_stds,
               "mad_sequence": dyn_mads, "is_high_activity": high, "eval_str": dyn_eval}

    sc = acfg["score"]
    score = 100.0
    # 严重冻结直接将分数置零；其他情况下依次扣除平线、伪影和活动状态惩罚。
    if max_flat > flat_cfg["severe_freeze_duration_sec"]:
        score = 0.0
    elif np.isfinite(flat_ratio):
        score -= flat_ratio * sc["flatline_rate_penalty_per_pct"]
    if np.isfinite(motion_rate):
        score -= motion_rate * sc["motion_rate_penalty_per_pct"]
    if np.isfinite(high_rate):
        if high_rate < dyn["too_static_below_pct"]:
            score -= sc["dynamic_activity_penalty_too_static"]
        elif high_rate > dyn["high_activity_below_pct"]:
            score -= sc["dynamic_activity_penalty_extreme"]
        elif dyn["normal_below_pct"] <= high_rate <= dyn["high_activity_below_pct"]:
            score -= sc["dynamic_activity_penalty_high"]
    score = float(np.clip(score, 0.0, 100.0))
    score_eval = _score_label(score, sc["excellent_min_score"], sc["usable_min_score"], sc["attention_min_score"])
    return {"flatline_result": flat, "motion_result": motion_result,
            "dynamic_activity_calidity": dynamic, "quality_score": score, "eval_str": score_eval,
            "magnitude_raw": raw_magnitude, "magnitude": magnitude}


def _fmt(x: float, digits: int = 2) -> str:
    """报告格式化：有限数字按指定小数位输出，无效值显示 NaN。"""
    return f"{x:.{digits}f}" if np.isfinite(x) else "NaN"


def _format_subject(name: str, integrity: dict[str, Any], ppg_results: dict[str, Any],
                    best_channel: str, best_score: float, acc: dict[str, Any] | None,
                    gap_cfg: dict[str, Any], acc_cfg: dict[str, Any]) -> str:
    """把单个被试的数据完整性、各 PPG 通道和 ACC 指标排版为报告文本。"""
    lines = ["", "--------------------------------------------------------", f"【组别】: {name}",
             "--------------------------------------------------------", "【数据完整性】"]
    completeness_warning = "" if integrity.get("completeness_ok", True) else f" [告警 <{_fmt(integrity.get('minimum_completeness_pct', 95.0))}%]"
    lines.append(f"  总体完整度: {_fmt(integrity['sample_completeness'])}%{completeness_warning}")

    from zoneinfo import ZoneInfo
    tz = ZoneInfo("Asia/Shanghai")
    def _fmt_ms(ms):
        try:
            return datetime.fromtimestamp(ms / 1000.0, tz).strftime("%Y-%m-%d %H:%M:%S")
        except (OSError, OverflowError, ValueError):
            return f"异常时间戳({ms / 1000.0:.0f}s)"

    start_ms = integrity.get("analysis_start_ms", math.nan)
    end_ms = integrity.get("analysis_end_ms", math.nan)
    if np.isfinite(start_ms) and np.isfinite(end_ms):
        lines.append(f"  时间范围: {_fmt_ms(start_ms)} 到 {_fmt_ms(end_ms)}")
        lines.append(
            f"  总时长: {_fmt(integrity.get('duration_hours', math.nan))} 小时 "
            f"({_fmt(integrity.get('duration_sec', math.nan), 0)} 秒)；"
            f"有数据时长: {_fmt(integrity.get('data_duration_hours', math.nan))} 小时"
        )
    n_files = integrity.get("n_files")
    if n_files is not None:
        skipped = int(integrity.get("n_files_skipped", 0))
        lines.append(f"  文件数: {n_files}（成功 {n_files - skipped}，跳过 {skipped}）")
    if int(integrity.get("session_count", 0)) > 1:
        lines.append(
            f"  时间簇: {integrity['session_count']}（保留主记录 {integrity.get('main_session_rows', 0)} 行；"
            "已排除孤立片段）"
        )
    excluded_rows = int(integrity.get("excluded_timestamp_rows", 0))
    if excluded_rows:
        if not integrity.get("timestamp_outlier_ok", True):
            warning = " [告警: 超过拒绝阈值]"
        elif integrity.get("timestamp_outlier_warning", False):
            warning = f" [告警 >{_fmt(integrity.get('timestamp_outlier_warn_pct', 1.0))}%]"
        else:
            warning = ""
        lines.append(
            f"  异常时间戳: {excluded_rows} 行 "
            f"({_fmt(integrity.get('excluded_timestamp_pct', math.nan))}%) 已排除{warning}"
        )
        if np.isfinite(integrity.get("excluded_timestamp_min_ms", math.nan)):
            lines.append(
                f"    异常范围: {_fmt_ms(integrity['excluded_timestamp_min_ms'])} 到 "
                f"{_fmt_ms(integrity['excluded_timestamp_max_ms'])}"
            )
    for group, info in integrity["groups"].items():
        lines.append(f"  -- {group} 信号 --")
        lines.append(f"    有效采样率: {_fmt(info['fs_valid'])} Hz, 采样完整度: {_fmt(info['sample_completeness'])}% (缺 {_fmt(info['missing_pct'])}%), NaN异常秒: {_fmt(info['invalid_ratio'])}%")
        for col, value in info["nan_percent"].items():
            lines.append(f"    -> {col} NaN占比: {_fmt(value)}%")

    per_second = integrity.get("per_second")
    if per_second:
        lines.append("  -- 每秒采样点数 --")
        lines.append(f"    标称 {per_second['nominal_count']} 点/秒；总秒数 {per_second['total_seconds']}；空秒 {per_second['empty_seconds']}；最长连续空秒 {per_second['longest_empty_run_sec']}s")
        lines.append(f"    精确标称秒: {per_second['exact_seconds']}/{per_second['total_seconds']} ({_fmt(per_second['exact_ratio_pct'])}%)；容差(±{per_second['tolerance_pct']:.0f}%)内: {per_second['within_tolerance_seconds']}/{per_second['total_seconds']} ({_fmt(per_second['within_tolerance_ratio_pct'])}%)")
        warning = "" if per_second["non_nominal_is_ok"] else f" [告警 >{per_second['non_nominal_limit_pct']:.0f}%]"
        lines.append(f"    非标称秒: {per_second['non_nominal_seconds']}/{per_second['total_seconds']} ({_fmt(per_second['non_nominal_ratio_pct'])}%){warning}")
        if per_second["distribution"]:
            distribution_text = " | ".join(
                f"{'其余' if item['count'] < 0 else str(item['count']) + '点'} {item['seconds']}秒({_fmt(item['pct'])}%)"
                for item in per_second["distribution"]
            )
            lines.append(f"    点数分布: {distribution_text}")
        if np.isfinite(per_second["estimated_missing_samples"]):
            packet_note = ""
            if per_second["packet_samples"] > 1 and np.isfinite(per_second["estimated_missing_packets"]):
                packet_note = f"，约 {per_second['estimated_missing_packets']:.0f} 包 (按 {per_second['packet_samples']} 点/包推断)"
            lines.append(f"    估计缺失: {per_second['estimated_missing_samples']:.0f} 点 ({_fmt(per_second['estimated_missing_pct'])}%){packet_note}")
        resolution = integrity.get("timestamp_resolution_ms")
        if np.isfinite(resolution) and integrity.get("sample_rate_hz", 0) > 0:
            interval_ms = 1000.0 / integrity["sample_rate_hz"]
            resolution_note = ""
            if resolution > interval_ms * 1.5:
                resolution_note = f"（粗于采样间隔 {interval_ms:.1f} ms，无法校验亚秒级丢点）"
            lines.append(f"    时间戳分辨率: {resolution / 1000.0:.3f} s{resolution_note}")

    if integrity["gap_count"]:
        lines.append(f"  时间断层警告: 共 {integrity['gap_count']} 处超过 {gap_cfg['timestamp_gap_warning_sec']} 秒")
        for t0, t1, dt in integrity["gap_examples"]:
            a = _fmt_ms(t0)
            b = _fmt_ms(t1)
            lines.append(f"    缺失: {a} 到 {b} (时长: {dt:.1f} 秒)")
    for channel, r in ppg_results.items():
        baseline = r["baseline"]
        step_text = ""
        if baseline.get("drift_type") == "阶跃型":
            step_text = f" | 直流阶跃: {_fmt(baseline.get('max_step_pct'))}% ({baseline.get('step_evaluation', '')})"
        snr = r["snr"]
        band_text = ""
        if np.isfinite(snr.get("noise_band_low_hz", math.nan)) and np.isfinite(snr.get("noise_band_high_hz", math.nan)):
            band_text = f", {snr['noise_band_low_hz']:.0f}-{snr['noise_band_high_hz']:.0f}Hz"
        lines.extend([
            "------------------------------------", f"【PPG: {channel}】",
            f"  尖峰率: {_fmt(r['spike']['spike_rate'])}% ({r['spike']['evaluation']}) | 基线漂移: {_fmt(baseline['drift_ratio_pct'])}% ({baseline['evaluation']}){step_text}",
            f"  检测率: {_fmt(r['pulse']['mean_detection_rate'])}% ({r['pulse']['evaluation']}) | IBI异常: {_fmt(r['ibi']['bad_rate'])}% ({r['ibi']['evaluation']})",
            f"  PPI: {_fmt(r['periodicity']['mean_ppi'])}% ({r['periodicity']['evaluation']}) | DC-SNR: {_fmt(snr['snr_db'])} dB ({snr['evaluation']}{band_text})",
            f"  >> 综合得分: {_fmt(r['quality_score'])} 分 ({r['overall_eval']})",
        ])
    if best_channel:
        lines.append(f"🏆 最优 PPG 通道: [ {best_channel} ] (综合得分: {_fmt(best_score)} 分)")
    if acc is not None:
        fr = acc["flatline_result"]
        lines.extend(["------------------------------------", "【ACC】", "  冻结检测:"])
        prefixes = ["最大平线", "第二大平线", "第三大平线"]
        for i, dur in enumerate(fr["top3_durations"]):
            if dur > 0:
                lines.append(f"    {prefixes[i]}: {dur:.2f}s, 次数: {fr['top3_counts'][i]}次, 占比: {fr['top3_ratios'][i]:.2f}%")
        if fr["max_flat_duration_sec"] > acc_cfg["flatline"]["severe_freeze_duration_sec"]:
            lines.append("    >> 警告: 最长冻结超过5分钟，设备可能卡死！")
        lines.extend([
            f"  运动伪影率: {_fmt(acc['motion_result']['motion_artifact_rate'])}% ({acc['motion_result']['eval_str']})",
            f"  动态活动有效性: {_fmt(acc['dynamic_activity_calidity']['high_activity_rate'])}% ({acc['dynamic_activity_calidity']['eval_str']})",
            f"  >> 综合得分: {_fmt(acc['quality_score'])} 分 ({acc['eval_str']})",
        ])
    lines.append("================================================")
    return "\n".join(lines)


def _filter_time_outliers(data: dict[str, np.ndarray], cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """按主时间簇/中位时间窗口过滤异常或孤立时间戳；用于 PPG/ACC 指标。"""
    icfg = cfg["input"]
    t = np.asarray(data[icfg["timestamp_column"]], dtype=float)
    mask, _ = _time_filter(t, cfg)
    if mask.sum() == len(t):
        return data
    out: dict[str, np.ndarray] = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == t.shape[0]:
            out[key] = value[mask]
        else:
            out[key] = value
    return out


def _downsample_envelope(values: np.ndarray, max_points: int):
    """按桶取 min/max/中心，保留尖峰和趋势；用于整夜大信号绘图。"""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n == 0:
        empty = np.array([], dtype=float)
        return np.array([], dtype=int), empty, empty
    if n <= max_points:
        idx = np.arange(n)
        return idx, x.copy(), x.copy()
    edges = np.linspace(0, n, max_points + 1).astype(np.int64)
    starts = np.clip(edges[:-1], 0, n - 1)
    ends = np.clip(edges[1:], 1, n)
    centers = np.clip((starts + ends - 1) // 2, 0, n - 1)
    lo = np.fmin.reduceat(x, starts)
    hi = np.fmax.reduceat(x, starts)
    return centers, lo, hi


def save_subject_plots(name: str, clean_data: dict[str, np.ndarray], integrity: dict[str, Any],
                       ppg_results: dict[str, Any], acc: dict[str, Any] | None,
                       best_channel: str, best_score: float, plot_dir: Path,
                       cfg: dict[str, Any]) -> None:
    """生成单个被试的整夜趋势、时间戳诊断和 PPG 波形抽查图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    from zoneinfo import ZoneInfo

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    t_ms = np.asarray(clean_data[cfg["input"]["timestamp_column"]], dtype=float)
    if not len(t_ms):
        return
    t0 = float(t_ms[0])
    hours = (t_ms - t0) / 3600000.0
    span_h = float(hours[-1]) if len(hours) > 1 else 0.0
    tz = ZoneInfo("Asia/Shanghai")
    start_dt = datetime.fromtimestamp(t0 / 1000.0, tz)
    end_dt = datetime.fromtimestamp(float(t_ms[-1]) / 1000.0, tz)
    fs = float(cfg["input"]["sample_rate_hz"])
    max_points = int(cfg["report"].get("plot_max_points", 6000))
    dpi = int(cfg["report"].get("plot_dpi", 120))
    formats = cfg["report"].get("plot_formats", ["png"])
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(name))

    def clock_formatter(value, _pos):
        dt = start_dt + timedelta(hours=float(value))
        return dt.strftime("%m-%d %H:%M") if span_h > 20 else dt.strftime("%H:%M")

    # ---------------- 图 1：3 个 PPG 原始波形 + ACC 合加速度（4 个子图） ----------------
    sec = np.floor(t_ms / 1000.0).astype(np.int64)
    uniq_sec, inv = np.unique(sec, return_inverse=True)
    elapsed_h = (uniq_sec * 1000.0 - t0) / 3600000.0

    fig = plt.figure(figsize=(16, 12), constrained_layout=True)
    gs = fig.add_gridspec(4, 2, width_ratios=[5.0, 1.35])
    ax_g = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[1, 0], sharex=ax_g)
    ax_i = fig.add_subplot(gs[2, 0], sharex=ax_g)
    ax_acc = fig.add_subplot(gs[3, 0], sharex=ax_g)
    ax_txt = fig.add_subplot(gs[:, 1])
    fig.suptitle(f"{name} 睡眠信号 QC 概览  |  {start_dt:%m-%d %H:%M}–{end_dt:%m-%d %H:%M}",
                 fontsize=15)

    eps = 1e-9
    for ax, ch in zip((ax_g, ax_r, ax_i), cfg["input"]["ppg_channels"]):
        if ch not in clean_data:
            ax.set_ylabel(f"{ch}\n(missing)")
            continue
        x = np.asarray(clean_data[ch], dtype=float)
        idx, lo, hi = _downsample_envelope(x, max_points)
        tt = hours[idx]
        ax.fill_between(tt, lo, hi, alpha=0.15)
        ax.plot(tt, (lo + hi) / 2.0, lw=0.8)
        ax.set_ylabel(f"{ch}\n(raw)")
        ax.grid(alpha=0.2)

    cols = cfg["input"]["acc_columns"]
    if acc is not None and "magnitude" in acc:
        mag = np.asarray(acc["magnitude"], dtype=float) / 1000.0
    else:
        mag = np.sqrt(sum(np.square(np.asarray(clean_data[c], dtype=float)) for c in cols)) / 1000.0
    idx, lo, hi = _downsample_envelope(mag, max_points)
    tt = hours[idx]
    ax_acc.plot(tt, (lo + hi) / 2.0, color="tab:green", lw=0.8)
    ax_acc.fill_between(tt, lo, hi, color="tab:green", alpha=0.15)
    ax_acc.set_ylabel("ACC |a|\n(g)")
    ax_acc.set_xlabel("Clock time")
    ax_acc.grid(alpha=0.2)

    for ax in (ax_g, ax_r, ax_i, ax_acc):
        ax.xaxis.set_major_formatter(FuncFormatter(clock_formatter))
        ax.xaxis.set_major_locator(MaxNLocator(8))
        ax.set_xlim(0, max(span_h, eps))
    for ax in (ax_g, ax_r, ax_i):
        ax.tick_params(labelbottom=False)

    lines = [
        f"{name}",
        f"完整度 {integrity['sample_completeness']:.2f}% | fs {fs:.2f} Hz",
        f"时长 {integrity.get('duration_hours', float('nan')):.2f} h | 文件 {integrity.get('n_files', '?')}",
        f"时间簇 {integrity.get('session_count', '?')} | 排除时间戳 {integrity.get('excluded_timestamp_rows', 0)} 行",
        f"最佳通道 {best_channel} : {best_score:.2f}",
        "",
    ]
    for ch, r in ppg_results.items():
        lines.append(f"{ch}: {r['quality_score']:.2f}")
        lines.append(f"  IBI {r['ibi']['bad_rate']:.1f}%  PPI {r['periodicity']['mean_ppi']:.1f}%")
        lines.append(f"  SNR {r['snr']['snr_db']:.1f}dB  drift {r['baseline']['drift_ratio_pct']:.1f}%")
        lines.append(f"  det {r['pulse']['mean_detection_rate']:.1f}%  spike {r['spike']['spike_rate']:.2f}%")
    if acc is not None:
        lines += [
            "",
            f"ACC: {acc['quality_score']:.2f}",
            f"  运动伪影 {acc['motion_result']['motion_artifact_rate']:.1f}%",
            f"  动态活动 {acc['dynamic_activity_calidity']['high_activity_rate']:.1f}%",
        ]
    lines += [
        "",
        f"断层 >{cfg['data_integrity']['timestamp_gap_warning_sec']:.0f}s: {integrity['gap_count']} 处",
        "",
        "指标口径：",
        "  检测率/PPI/运动/动态活动 = 30s 窗、5s 步的窗口均值",
        "  IBI/DC-SNR/尖峰/冻结 = 整段统计",
        "  完整度/每秒点数 = 1s 桶",
        "",
        "PPG 为原始值，未归一化、未加粗；",
        "ACC 为三轴合加速度 |a|。",
    ]
    ax_txt.axis("off")
    ax_txt.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                          edgecolor="#cccccc", alpha=0.95))

    for fmt in formats:
        fig.savefig(plot_dir / f"{safe}_signals.{fmt}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # ---------------- 图 2：ACC / PPG 每秒有效样本数 ----------------
    fig, (ax_sa, ax_sp) = plt.subplots(1, 2, figsize=(16, 5), constrained_layout=True)
    t_h = (uniq_sec * 1000.0 - t0) / 3600000.0
    rate_panels = [
        (ax_sa, cfg["input"]["acc_columns"], "ACC 每秒有效样本数", "tab:blue", "ACC"),
        (ax_sp, cfg["input"]["ppg_channels"], "PPG 每秒有效样本数", "tab:green", "PPG"),
    ]
    for ax, columns, title, color, group in rate_panels:
        valid = np.ones(len(t_ms), dtype=bool)
        for c in columns:
            if c in clean_data:
                valid &= np.isfinite(np.asarray(clean_data[c], dtype=float))
        counts = np.bincount(inv[valid], minlength=len(uniq_sec))
        ax.step(t_h, counts, where="post", lw=0.6, color=color)
        ax.axhline(fs, color="red", ls="--", lw=0.8, label=f"expected {fs:.1f} Hz")
        actual = integrity.get("groups", {}).get(group, {}).get("fs_valid", float("nan"))
        if np.isfinite(actual):
            ax.axhline(actual, color="orange", ls=":", lw=0.9, label=f"actual {actual:.2f} Hz")
        ax.set_title(title)
        ax.set_xlabel("Time (hours)")
        ax.set_ylabel("samples / second")
        ax.set_xlim(0, max(span_h, eps))
        ax.set_ylim(0, max(fs * 1.4, float(np.nanmax(counts)) * 1.1))
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{name} 每秒有效样本数  |  {start_dt:%m-%d %H:%M}–{end_dt:%m-%d %H:%M}", fontsize=14)
    for fmt in formats:
        fig.savefig(plot_dir / f"{safe}_sample_rate.{fmt}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # ---------------- 图 3：原始时间戳顺序与 Δ seconds ----------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), constrained_layout=True)
    ax1.plot(np.arange(len(t_ms)), hours, lw=0.5, color="tab:blue", rasterized=True)
    ax1.set_xlabel("Sample index")
    ax1.set_ylabel("Elapsed time (h)")
    ax1.set_title("原始时间戳顺序（正常应是一条近似直线）")
    ax1.grid(alpha=0.2)
    ax1.text(0.01, 0.98,
             f"{start_dt:%m-%d %H:%M}–{end_dt:%m-%d %H:%M}  ({span_h:.2f} h)\n"
             f"时间簇 {integrity.get('session_count', '?')} | "
             f"异常/孤立时间戳已排除: {integrity.get('excluded_timestamp_rows', 0)} 行",
             transform=ax1.transAxes, va="top", fontsize=8,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9))

    if len(uniq_sec) > 1:
        diffs = np.diff(uniq_sec)
        ax2.plot(elapsed_h[1:], diffs, lw=0.6, color="tab:blue", label="Δ seconds")
        gap_warn = cfg["data_integrity"]["timestamp_gap_warning_sec"]
        gap_mask = diffs > gap_warn
        if gap_mask.any():
            ax2.scatter(elapsed_h[1:][gap_mask], diffs[gap_mask], color="red", s=18,
                        zorder=3, label=f"gap > {gap_warn:.0f}s")
        ax2.set_yscale("symlog", linthresh=3)
        ax2.set_yticks([0, 1, 2, 3, 5, 10, 20, 50, 100])
        ax2.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}"))
        ax2.set_ylim(0, max(5.0, float(np.max(diffs)) * 1.1))
        ax2.set_ylabel("Δ seconds")
        ax2.set_xlabel("Clock time")
        ax2.xaxis.set_major_formatter(FuncFormatter(clock_formatter))
        ax2.xaxis.set_major_locator(MaxNLocator(8))
        ax2.grid(alpha=0.2, which="both")
        ax2.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{name} 时间戳诊断（原始顺序）", fontsize=14)
    for fmt in formats:
        fig.savefig(plot_dir / f"{safe}_timestamps.{fmt}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    # ---------------- 图 3：最佳 PPG 通道波形抽查 ----------------
    channel = best_channel if best_channel in clean_data else next(
        (c for c in cfg["input"]["ppg_channels"] if c in clean_data), None)
    if channel is not None:
        x = np.asarray(clean_data[channel], dtype=float)
        n = len(x)
        if n > int(60 * fs):
            fig, axes = plt.subplots(2, 3, figsize=(15, 7), constrained_layout=True)
            positions = [0.2, 0.5, 0.8]
            for j, pos in enumerate(positions):
                center = int(n * pos)
                start = max(0, center - int(2.5 * 60 * fs))
                end = min(n, start + int(5 * 60 * fs))
                seg = x[start:end]
                ax_top = axes[0, j]
                ax_bot = axes[1, j]
                center_dt = datetime.fromtimestamp(float(t_ms[center]) / 1000.0, tz)
                ax_top.plot(np.arange(len(seg)) / fs / 60.0, seg - np.median(seg), lw=0.6)
                ax_top.set_title(f"{channel} @ {center_dt:%H:%M}")
                ax_top.set_ylabel("PPG (counts)")
                ax_top.set_xlabel("minutes")
                ax_top.grid(alpha=0.2)

                s0 = max(0, center - int(15 * fs))
                s1 = min(n, center + int(15 * fs))
                seg30 = x[s0:s1]
                tt = np.arange(len(seg30)) / fs
                base = seg30 - np.median(seg30)
                ax_bot.plot(tt, base, color="gray", lw=0.8, alpha=0.7, label="raw")
                try:
                    b, a = butter(3, [0.5, 4.0], btype="bandpass", fs=fs)
                    y = filtfilt(b, a, seg30)
                    scale = np.std(base) / (np.std(y) + 1e-9)
                    ax_bot.plot(tt, y * scale, color="tab:red", lw=1.0, alpha=0.85, label="0.5–4Hz")
                except ValueError:
                    pass
                ax_bot.set_xlabel("seconds")
                ax_bot.grid(alpha=0.2)
            fig.suptitle(f"{name} 最佳 PPG 通道 {channel} 波形抽查（上：5min 趋势；下：30s 原始/带通）",
                         fontsize=13)
            for fmt in formats:
                fig.savefig(plot_dir / f"{safe}_ppg_zoom.{fmt}", dpi=dpi, bbox_inches="tight")
            plt.close(fig)


def _parse_psg_datetime(text: str):
    s = text.strip().replace("/", "-").replace("T", " ")
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        try:
            return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None


def _find_psg_for_folder(folder: Path) -> dict[str, Any]:
    """在 <session>/PSG/ 下查找 睡眠分期.txt，取首帧开始到尾帧结束。"""
    psg_dir = folder.parent / "PSG"
    result = {"present": False, "parsed": False, "path": "", "start": None, "end": None,
              "duration_h": math.nan, "frames": 0}
    if not psg_dir.is_dir():
        return result
    candidates = sorted(psg_dir.rglob("睡眠分期.txt"))
    if not candidates:
        candidates = sorted(psg_dir.rglob("*睡眠分期*.txt"))
    if not candidates:
        return result
    preferred = [p for p in candidates if p.parent.name == "睡眠分期"]
    path = preferred[0] if preferred else candidates[0]
    result["present"] = True
    result["path"] = str(path)
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return result
    pattern = re.compile(
        r'(\d{4}[-/]\d{1,2}[-/]\d{1,2}[ T]\d{1,2}:\d{2}:\d{2})\s*(?:至|到|~)\s*'
        r'(\d{4}[-/]\d{1,2}[-/]\d{1,2}[ T]\d{1,2}:\d{2}:\d{2})'
    )
    matches = pattern.findall(text)
    if not matches:
        return result
    starts = [dt for a, _ in matches if (dt := _parse_psg_datetime(a)) is not None]
    ends = [dt for _, b in matches if (dt := _parse_psg_datetime(b)) is not None]
    if not starts or not ends:
        return result
    start = min(starts)
    end = max(ends)
    result.update({
        "parsed": True,
        "start": start,
        "end": end,
        "duration_h": (end - start).total_seconds() / 3600.0,
        "frames": len(matches),
    })
    return result


def _display_width(text: str) -> int:
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in str(text))


def _pad_cell(text: str, width: int) -> str:
    s = str(text)
    return s + " " * max(0, width - _display_width(s))


def _format_summary_table(rows: list[dict[str, Any]]) -> str:
    """生成报告顶部的各组概览表（含 PSG 时间）。"""
    from zoneinfo import ZoneInfo
    tz = ZoneInfo("Asia/Shanghai")

    def _ms_to_text(ms):
        if ms is None or not np.isfinite(ms):
            return "-"
        try:
            return datetime.fromtimestamp(ms / 1000.0, tz).strftime("%m-%d %H:%M")
        except (OSError, OverflowError, ValueError):
            return "异常"

    def _dt_to_text(dt):
        return dt.strftime("%m-%d %H:%M") if isinstance(dt, datetime) else "-"

    headers = ["组名", "时间", "时长", "完整度", "最佳通道", "green分数", "说明",
               "PSG", "PSG开始", "PSG结束", "PSG时长", "PSG帧数"]
    table_rows = []
    for row in rows:
        psg = row.get("psg") or {}
        if psg.get("present"):
            psg_flag = "有"
            if psg.get("parsed"):
                psg_start = _dt_to_text(psg.get("start"))
                psg_end = _dt_to_text(psg.get("end"))
                psg_dur = f"{psg['duration_h']:.2f}h"
                psg_frames = str(psg.get("frames", "-"))
            else:
                psg_start = psg_end = psg_dur = psg_frames = "-"
        else:
            psg_flag = "无"
            psg_start = psg_end = psg_dur = psg_frames = "-"
        start_ms = row.get("start_ms", math.nan)
        end_ms = row.get("end_ms", math.nan)
        time_text = f"{_ms_to_text(start_ms)} → {_ms_to_text(end_ms)}"
        dur = row.get("duration_h", math.nan)
        comp = row.get("completeness", math.nan)
        green = row.get("green_score", math.nan)
        cells = [
            row.get("name", "-"),
            time_text,
            f"{dur:.2f}h" if np.isfinite(dur) else "-",
            f"{comp:.2f}%" if np.isfinite(comp) else "-",
            row.get("best_channel") or "-",
            f"{green:.2f}" if np.isfinite(green) else "-",
            row.get("note", "-"),
            psg_flag, psg_start, psg_end, psg_dur, psg_frames,
        ]
        table_rows.append([str(c) for c in cells])
    widths = []
    for i, header in enumerate(headers):
        width = _display_width(header)
        for r in table_rows:
            width = max(width, _display_width(r[i]))
        widths.append(width)
    header_line = " | ".join(_pad_cell(headers[i], widths[i]) for i in range(len(headers)))
    sep_line = "-+-".join("-" * widths[i] for i in range(len(headers)))
    body = [" | ".join(_pad_cell(r[i], widths[i]) for i in range(len(headers))) for r in table_rows]
    return "\n".join([
        header_line, sep_line, *body, "",
        "说明：green分数为 greenData 综合分；PSG时间为 睡眠分期.txt 首帧开始到尾帧结束。",
    ])


def process_subject(folder: Path, cfg: dict[str, Any],
                    plot_dir: Path | None = None,
                    name: str | None = None) -> tuple[str, bool, str, dict[str, Any]]:
    """处理单个被试：读数据、算指标、选最佳 PPG 通道并判定是否可用。"""
    display_name = str(name) if name else folder.name
    icfg = cfg["input"]
    stage_times: dict[str, float] = {}
    stage_started = time.perf_counter()
    data, files = _read_subject(folder, cfg)
    clean_data = _filter_time_outliers(data, cfg)
    stage_times["CSV读取"] = time.perf_counter() - stage_started
    stage_started = time.perf_counter()
    integrity = analyze_integrity(data, cfg)
    integrity["n_files"] = len(files)
    integrity["n_files_skipped"] = int(len(data.get("_skipped_files", np.array([], dtype=object))))
    stage_times["完整性检查"] = time.perf_counter() - stage_started
    fs = float(icfg["sample_rate_hz"])
    ppg_results = {}
    best_channel, best_score = "", -1.0
    for channel in icfg["ppg_channels"]:
        values = clean_data.get(channel)
        if values is None or not np.isfinite(values).any():
            continue
        stage_started = time.perf_counter()
        res = ppg_quality(values, fs, channel, cfg)
        stage_times[f"PPG-{channel}"] = time.perf_counter() - stage_started
        ppg_results[channel] = res
        if res["quality_score"] > best_score:
            # 以综合分最高的通道作为该被试的最佳 PPG 通道。
            best_channel, best_score = channel, res["quality_score"]
    acc = None
    acc_score = -1.0
    acc_cols = icfg["acc_columns"]
    if len(acc_cols) >= 3 and all(c in clean_data for c in acc_cols):
        stage_started = time.perf_counter()
        acc = acc_quality(clean_data[icfg["timestamp_column"]],
                          [clean_data[c] for c in acc_cols[:3]], fs, cfg)
        stage_times["ACC"] = time.perf_counter() - stage_started
        acc_score = acc["quality_score"]
    report = _format_subject(display_name, integrity, ppg_results, best_channel, best_score,
                             acc, cfg["data_integrity"], cfg["acc"])
    # 阶段耗时用于确认优化是否生效，并区分数据读取、PPG 三通道和 ACC 的占比。
    timing_lines = ["", "【阶段耗时】"]
    timing_lines.extend(f"  {name}: {duration:.2f} 秒" for name, duration in stage_times.items())
    report += "\n" + "\n".join(timing_lines) + "\n"
    skipped = data.get("_skipped_files", np.array([], dtype=object))
    if len(skipped):
        report += "\n[读取警告]\n" + "\n".join(f"  {s}" for s in skipped)
    timestamp_warnings = data.get("_timestamp_warnings", np.array([], dtype=object))
    if len(timestamp_warnings):
        report += "\n[时间戳警告]\n" + "\n".join(f"  {warning}" for warning in timestamp_warnings)
    if plot_dir is not None and cfg["report"].get("generate_plots", True):
        try:
            plot_dir.mkdir(parents=True, exist_ok=True)
            save_subject_plots(display_name, clean_data, integrity, ppg_results, acc,
                               best_channel, best_score, plot_dir, cfg)
        except Exception as exc:
            report += f"\n[绘图警告] {type(exc).__name__}: {exc}\n"
            print(f"[绘图警告] {display_name}: {exc}", file=sys.stderr, flush=True)
    available = (best_score >= cfg["ppg"]["availability_min_score"] and
                 acc_score >= cfg["acc"]["availability_min_score"] and integrity["is_valid"])
    if not integrity["is_valid"]:
        reason = "数据完整性不合格"
    elif acc is not None and acc["flatline_result"]["max_flat_duration_sec"] > cfg["acc"]["flatline"]["severe_freeze_duration_sec"]:
        reason = "ACC综合得分:0, 设备可能卡死!"
    elif best_score < cfg["ppg"]["availability_min_score"] and acc_score < cfg["acc"]["availability_min_score"]:
        reason = f"PPG得分低({best_score:.1f}), ACC得分低({acc_score:.1f})"
    elif best_score < cfg["ppg"]["availability_min_score"]:
        reason = f"PPG得分低({best_score:.1f})"
    elif acc_score < cfg["acc"]["availability_min_score"]:
        reason = f"ACC得分低({acc_score:.1f})"
    else:
        reason = ""
    integrity_warning = ""
    per_second = integrity.get("per_second", {})
    if per_second and not per_second.get("non_nominal_is_ok", True):
        integrity_warning = f", 完整性告警: 非标称秒 {per_second['non_nominal_ratio_pct']:.2f}%"
    if available:
        summary = f"{display_name} ({best_channel}{integrity_warning})"
    else:
        summary = f"{display_name} ({reason or '读取异常'})"
    psg = _find_psg_for_folder(folder)
    green_score = ppg_results.get("greenData", {}).get("quality_score", math.nan)
    if available:
        note = "可用" + ("（完整性告警）" if integrity_warning else "")
    else:
        note = f"不可用：{reason or '读取异常'}"
    details = {
        "name": display_name,
        "start_ms": integrity.get("analysis_start_ms", math.nan),
        "end_ms": integrity.get("analysis_end_ms", math.nan),
        "duration_h": integrity.get("duration_hours", math.nan),
        "completeness": integrity.get("sample_completeness", math.nan),
        "best_channel": best_channel or "-",
        "green_score": green_score,
        "note": note,
        "psg": psg,
    }
    return report, available, summary, details


def run(config_path: Path) -> Path:
    """遍历被试目录并逐组写入报告，同时打印每组和全程耗时。"""
    total_started = time.perf_counter()
    cfg = load_config(config_path)
    root = Path(cfg["paths"]["input_root"])
    output_dir = Path(cfg["paths"]["report_output_dir"])
    if not root.is_dir():
        raise FileNotFoundError(f"输入根目录不存在：{root}")
    folder_mode = cfg["input"].get("subject_folders", "immediate_subfolders")
    pattern = cfg["input"]["file_pattern"]
    if folder_mode == "immediate_subfolders":
        folders = sorted(p for p in root.iterdir() if p.is_dir())
    elif folder_mode in ("recursive", "recursive_leaf_folders"):
        # 递归遍历所有层级，只保留“直接包含匹配 CSV”的文件夹。
        candidates = [root] + sorted(p for p in root.rglob("*") if p.is_dir())
        folders = []
        for candidate in candidates:
            try:
                if any(f.is_file() for f in candidate.glob(pattern)):
                    folders.append(candidate)
            except OSError:
                continue
        folders = sorted(set(folders), key=lambda p: "" if p == root else p.relative_to(root).as_posix())
    else:
        raise ValueError("input.subject_folders 仅支持 immediate_subfolders 或 recursive")
    if not folders:
        if folder_mode in ("recursive", "recursive_leaf_folders"):
            raise FileNotFoundError(f"输入目录下未找到包含 {pattern} 的文件夹：{root}")
        raise FileNotFoundError(f"输入目录下未找到被试子文件夹：{root}")

    available, unavailable = [], []
    table_rows: list[dict[str, Any]] = []
    stamp = datetime.now().astimezone().strftime("%Y%m%d%H%M")
    prefix = cfg["report"]["filename_prefix"]
    report_dir = output_dir / f"{prefix}_{stamp}"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{prefix}_{stamp}.txt"
    output_dir.mkdir(parents=True, exist_ok=True)
    image_note = (
        "睡眠 QC 报告文件夹\n"
        "====================\n"
        "本文件夹包含：\n"
        "1. 睡眠数据QC报告_*.txt：完整指标文本报告\n"
        "2. <组名>_signals.png：3 个 PPG 原始波形 + ACC 合加速度（4 个子图）+ 指标摘要\n"
        "3. <组名>_sample_rate.png：ACC/PPG 每秒有效样本数（横轴时间，含 expected/actual 线）\n"
        "4. <组名>_timestamps.png：原始时间戳顺序 + 相邻秒 Δ seconds（1/2/3s...）\n"
        "5. <组名>_ppg_zoom.png：最佳 PPG 通道 5min 趋势 + 30s 波形抽查\n\n"
        "指标口径：\n"
        "- 30s 窗、5s 步：检测率、PPI、运动伪影、动态活动（报告显示窗口均值）\n"
        "- 整段信号：IBI、DC-SNR、尖峰率、冻结/平线\n"
        "- 1s 桶：总体完整度、每秒采样点数\n"
    )
    (report_dir / "图像说明.txt").write_text(image_note, encoding="utf-8-sig")
    # 报告文件在处理前创建；整个批次只打开一次，每组结果写完即 flush，
    # 因此即使后续数据组耗时或出错，也能立即查看已完成的前几组结果。
    encoding = cfg["report"].get("encoding", "utf-8-sig")
    start_text = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    preamble = [
        "========================================================",
        "             睡眠数据质量评估报告",
        f"             开始时间：{start_text}",
        f"             数据组数量：{len(folders)}",
        "========================================================",
        "【全局汇总】",
        "可用数据（[SUMMARY_AVAILABLE_COUNT]）：[SUMMARY_AVAILABLE]",
        "不可用数据（[SUMMARY_UNAVAILABLE_COUNT]）：[SUMMARY_UNAVAILABLE]",
        "总耗时：[SUMMARY_ELAPSED]",
        "结束时间：[SUMMARY_FINISHED]",
        "========================================================",
        "【各组概览】",
        "[SUMMARY_TABLE]",
        "========================================================",
        "【指标口径】",
        "  滑窗类（检测率/PPI/运动伪影/动态活动）：30s 窗、5s 步，报告为窗口均值/比例",
        "  整段类（IBI/DC-SNR/尖峰率/冻结）：整段信号",
        "  完整度/每秒点数：1s 桶",
        "========================================================",
        "",
        "【具体信息如下】",
        "",
    ]

    with report_path.open("w", encoding=encoding, newline="") as report_file:
        report_file.write("\n".join(preamble))
        report_file.flush()

        for i, folder in enumerate(folders, 1):
            if folder_mode == "immediate_subfolders":
                display_name = folder.name
            elif folder == root:
                display_name = root.name
            else:
                display_name = folder.relative_to(root).as_posix()
            print(f"正在处理 ({i}/{len(folders)}): {display_name}", flush=True)
            subject_started = time.perf_counter()
            try:
                section, ok, summary, details = process_subject(folder, cfg, report_dir, name=display_name)
                available_list = available if ok else unavailable
                available_list.append(summary)
                table_rows.append(details)
            except Exception as exc:
                # 单个被试失败时将错误写入报告并继续下一组，便于集中排查。
                section = f"\n\n[警告] {display_name} 处理失败: {type(exc).__name__}: {exc}\n"
                unavailable.append(f"{display_name} (读取异常)")
                print(f"处理失败 {display_name}: {exc}", file=sys.stderr, flush=True)
                table_rows.append({
                    "name": display_name,
                    "start_ms": math.nan,
                    "end_ms": math.nan,
                    "duration_h": math.nan,
                    "completeness": math.nan,
                    "best_channel": "-",
                    "green_score": math.nan,
                    "note": f"不可用：读取异常({type(exc).__name__})",
                    "psg": _find_psg_for_folder(folder),
                })

            # 处理时间在报告中和控制台各记录一次；perf_counter 用于精确测量耗时。
            elapsed = time.perf_counter() - subject_started
            section += f"\n本组处理耗时：{elapsed:.2f} 秒\n"
            report_file.write(section)
            report_file.flush()
            print(f"已完成 ({i}/{len(folders)}): {display_name}，耗时 {elapsed:.2f} 秒", flush=True)

    # 最初报告顶部保留固定占位符，批处理期间各组结果仍持续追加并可查看。
    # 全部完成后一次性替换占位符，令全局汇总最终显示在报告最上方。
    available_text = "、".join(available) if available else "无"
    unavailable_text = "、".join(unavailable) if unavailable else "无"
    total_elapsed = time.perf_counter() - total_started
    finished_text = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    report_text = report_path.read_text(encoding=encoding)
    report_text = report_text.replace("[SUMMARY_AVAILABLE_COUNT]", str(len(available)), 1)
    report_text = report_text.replace("[SUMMARY_UNAVAILABLE_COUNT]", str(len(unavailable)), 1)
    report_text = report_text.replace("[SUMMARY_AVAILABLE]", available_text, 1)
    report_text = report_text.replace("[SUMMARY_UNAVAILABLE]", unavailable_text, 1)
    report_text = report_text.replace("[SUMMARY_ELAPSED]", f"{total_elapsed:.2f} 秒", 1)
    report_text = report_text.replace("[SUMMARY_FINISHED]", finished_text, 1)
    report_text = report_text.replace("[SUMMARY_TABLE]", _format_summary_table(table_rows), 1)
    report_path.write_text(report_text, encoding=encoding)

    # 包含最终写回汇总部分的时间，作为控制台打印的批次总耗时。
    total_elapsed = time.perf_counter() - total_started
    print(f"\n所有数据组处理完毕。总耗时 {total_elapsed:.2f} 秒。报告文件夹：{report_dir}；报告：{report_path}", flush=True)
    return report_path


def main() -> None:
    """命令行入口；允许指定配置路径，默认读取脚本同目录的 JSON 配置。"""
    parser = argparse.ArgumentParser(description="戒指 ACC/PPG 睡眠数据 QC")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("qc_config.json"),
                        help="JSON 配置文件路径；默认读取脚本同目录 qc_config.json")
    args = parser.parse_args()
    run(args.config.resolve())


if __name__ == "__main__":
    main()
