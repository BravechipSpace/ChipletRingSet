# -*- coding: utf-8 -*-
"""
运动心率数据质量控制（QC）脚本
=======================================================

目的
----
在进行运动心率算法研究之前，先回答三个问题：

1. 文件结构是否完整、时间戳是否可解析，以及实际采样率是多少？
2. 戒指原始信号（单路 PPG + 三轴 ACC）是否可用？
3. 如果提供了 Polar 金标准，它的对齐、覆盖率和质量是否足以支持 1 Hz 对比？

这段脚本不实现心率算法，它仅负责质量控制（QC）。Polar 是可选输入：
没有 Polar 时只做原始戒指数据 QC；有 Polar 时额外做金标准质量检查。

输出
----
    qc_out/qc_summary.csv          每条记录一行：状态、指标和问题
    qc_out/qc_summary.json         完整的结构化报告
    qc_out/qc_report.md            易读的报告
    qc_out/qc_dataset_summary.png  数据集级别的汇总图
    qc_out/qc_windows/*.csv        每条记录按秒统计的 QC 指标
    qc_out/qc_plots/*.png          每条记录的概览图 + 时间戳图 + 汇总图（不生成时频图）
    qc_out/preprocess_data/raw/    预处理后的原始戒指 CSV
    qc_out/preprocess_data/polar/  预处理后的 Polar CSV（有 Polar 时）

用法
----
    python -X utf8 hr_data_qc.py
    python -X utf8 hr_data_qc.py --config "E:\\...\\qc_config.json"
    python -X utf8 hr_data_qc.py --no-plots

配置
----
    默认读取脚本同目录下的 qc_config.json。配置中用 // 写的中文注释会在读取时
    自动剥离；原始数据路径和可选 Polar 路径都在配置的 paths 段中显式指定。
    QC 不依赖任何戒指 HR 结果文件。

依赖库: numpy, pandas, scipy, matplotlib
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
import sys
import tempfile
from pathlib import Path
import time
import warnings
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import signal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Windows 下优先使用中文字体，避免图表中文变成方框
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

warnings.filterwarnings("ignore", category=RuntimeWarning)

# v1.2 HR 算法使用的同源信号处理与特征提取。
# QC 的判定标签不变，但共享特征与 HR 算法保持同样的定义和命名。
from qc_features_v2 import (  # noqa: E402
    FEATURE_NAMES as HRV12_FEATURE_NAMES,
    extract_features as extract_hrv12_features,
    prepare_signals as prepare_hrv12_signals,
)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

TZ = timezone(timedelta(hours=8))       # 数据采集时间为北京时间（UTC+8）
EPS = 1e-12
PACKET_ROWS_DEFAULT = 10                # 原始 CSV：每个数据包 10 行


# ---------------------------------------------------------------------------
# 通用辅助函数
# ---------------------------------------------------------------------------

def to_py(x: Any) -> Any:
    """递归将 numpy 类型转换为可 JSON 序列化的 Python 类型。"""
    if isinstance(x, dict):
        return {str(k): to_py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_py(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        v = float(x)
        return None if not np.isfinite(v) else v
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float):
        return None if not np.isfinite(x) else x
    if isinstance(x, np.ndarray):
        return [to_py(v) for v in x.tolist()]
    if isinstance(x, (datetime,)):
        return x.isoformat()
    return x


def finite(v: Any) -> Optional[float]:
    """返回 float(v)，若不是有限值则返回 None。"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def pct(v: Any, q: float = 50) -> Optional[float]:
    """计算忽略 NaN 后的百分位数。"""
    try:
        a = np.asarray(v, dtype=float)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return None
        return finite(np.percentile(a, q))
    except Exception:
        return None


def safe_median(v: Any) -> Optional[float]:
    return pct(v, 50)


def hms_to_sec(s: Any) -> float:
    """将 HH:MM:SS 或 HH:MM:SS.s 格式的时间转换为秒。"""
    try:
        parts = str(s).strip().split(":")
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        return float(parts[0])
    except Exception:
        return np.nan


def parse_dt(s: str) -> Optional[datetime]:
    """尝试按几种常见格式解析日期和时间字符串。"""
    s = str(s).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M:%S",
                "%Y%m%d_%H%M%S", "%Y%m%d%H%M%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def fmt_ts(epoch: Optional[float]) -> str:
    if epoch is None or not np.isfinite(epoch):
        return ""
    return datetime.fromtimestamp(epoch, tz=TZ).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def iso(epoch: Optional[float]) -> str:
    if epoch is None or not np.isfinite(epoch):
        return ""
    return datetime.fromtimestamp(epoch, tz=TZ).isoformat(timespec="milliseconds")


# ---------------------------------------------------------------------------
# 配置项
# ---------------------------------------------------------------------------

@dataclass
class QCConfig:
    # ---- 路径（全部来自 qc_config.json，也可用命令行覆盖）----
    root: str = ""
    raw_dir: str = ""
    polar_dir: str = ""
    out_dir: str = ""
    preprocess_dir: str = ""
    config_path: str = ""
    folder: Optional[str] = None
    max_records: Optional[int] = None

    # ---- 输入格式 ----
    subject_layout: str = "immediate_subfolders"   # immediate_subfolders: 根目录下每组一个文件夹
    raw_subdir: str = "戒指"                        # 每组数据中的原始戒指目录
    polar_subdir: str = "polar"                     # 每组数据中的 Polar 目录
    raw_pattern: str = "*.csv"
    polar_pattern: str = "*.CSV"
    polar_recursive: bool = True
    encoding: str = "utf-8-sig"
    delimiter: str = ","
    timestamp_column: str = "time"
    ppg_channels: List[str] = field(default_factory=lambda: ["green"])
    acc_columns: List[str] = field(default_factory=lambda: ["accX", "accY", "accZ"])
    timestamp_unit: str = "auto"                # auto | unix_milliseconds | unix_seconds | split_64bit
    write_preprocessed_data: bool = True

    # ---- 原始文件与 Polar 配对 ----
    polar_required: bool = False
    polar_available: bool = False               # 运行时状态：本次是否发现 Polar 文件
    max_pair_offset_s: float = 300.0

    # ---- 采样与窗口 ----
    nominal_fs: float = 100.0           # 厂家标称采样率；实际测得的采样率优先
    packet_rows: int = PACKET_ROWS_DEFAULT
    win_sec: float = 5.0
    hop_sec: float = 1.0
    hr_lo_bpm: float = 30.0
    hr_hi_bpm: float = 240.0
    band_lo_hz: float = 0.5
    band_hi_hz: float = 4.0
    make_plots: bool = True

    # ---- 质量评分 ----
    completeness_unusable_pct: float = 80.0
    ppg_usable_score: float = 60.0
    acc_usable_score: float = 60.0
    grade_excellent: float = 85.0
    grade_good: float = 70.0
    grade_attention: float = 55.0
    freeze_min_s: float = 1.0
    freeze_warn_s: float = 5.0
    freeze_fail_s: float = 30.0

    # ---- 文件级阈值 ----
    min_duration_s: float = 120.0
    min_polar_cov: float = 0.50
    max_abs_offset_s: float = 120.0
    max_clock_jump_s: float = 0.40
    max_missing_packet_frac: float = 0.01
    time_gap_threshold_s: float = 1.0
    fs_tolerance_frac: float = 0.10

    # ---- 窗口级阈值 ----
    acdc_min: float = 2e-4
    flat_frac_max: float = 0.10
    acc_std_min_mg: float = 20.0
    acc_std_max_mg: float = 1500.0
    coh_max_warn: float = 0.80
    cohat_warn: float = 0.60
    gait_frac_warn: float = 0.60
    hr_ratio_warn: float = 0.20
    hr_snr_warn: float = 2.0
    spec_entropy_warn: float = 0.88
    motion_threshold: float = 30.0
    # 原始 PPG 高频/脉冲型杂波检测
    hf_noise_ratio_warn: float = 0.25
    impulse_motion_max_mg: float = 60.0
    impulse_spike_count_warn: float = 5.0
    impulse_warn_frac: float = 0.20
    impulse_fail_frac: float = 0.90

    # ---- 文件级汇总阈值 ----
    bad_window_frac_warn: float = 0.25
    bad_window_frac_fail: float = 0.60
    spec_flat_frac_warn: float = 0.30
    hr_weak_frac_warn: float = 0.50


# ---------------------------------------------------------------------------
# JSON 配置读取（支持 // 与 /* */ 注释）
# ---------------------------------------------------------------------------

def strip_json_comments(text: str) -> str:
    """移除 JSON 字符串之外的注释，并去掉对象/数组末尾的多余逗号。"""
    out: List[str] = []
    i = 0
    in_str = False
    escape = False
    while i < len(text):
        ch = text[i]
        if in_str:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < len(text) and text[i + 1] == "/":
            while i < len(text) and text[i] not in "\r\n":
                i += 1
            continue
        if ch == "/" and i + 1 < len(text) and text[i + 1] == "*":
            i += 2
            while i + 1 < len(text) and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i = min(len(text), i + 2)
            continue
        out.append(ch)
        i += 1
    cleaned = "".join(out)
    return re.sub(r",\s*([}\]])", r"\1", cleaned)


def load_json_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.loads(strip_json_comments(f.read()))


def _cfg_get(data: Dict[str, Any], key: str, default: Any = None) -> Any:
    """按 a.b.c 的形式读取嵌套配置。"""
    cur: Any = data
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _resolve_path(value: Any, base_dir: str) -> str:
    if value is None or str(value).strip() == "":
        return ""
    p = os.path.expanduser(str(value).strip())
    if not os.path.isabs(p):
        p = os.path.join(base_dir, p)
    return os.path.abspath(p)


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def apply_config_file(cfg: QCConfig, data: Dict[str, Any], config_dir: str) -> None:
    """把 qc_config.json 的嵌套字段映射到 QCConfig。"""
    g = lambda key, default=None: _cfg_get(data, key, default)

    cfg.root = _resolve_path(g("paths.input_root", g("paths.root", cfg.root)), config_dir)
    cfg.out_dir = _resolve_path(
        g("paths.report_output_dir", g("paths.output_dir", cfg.out_dir)), config_dir)
    cfg.preprocess_dir = _resolve_path(
        g("paths.preprocess_dir", g("paths.normalized_raw_dir", cfg.preprocess_dir)),
        config_dir)

    cfg.subject_layout = str(g("input.subject_folders", cfg.subject_layout)).strip().lower()
    cfg.raw_subdir = str(g("input.raw_subdir", cfg.raw_subdir) or "")
    cfg.polar_subdir = str(g("input.polar_subdir", cfg.polar_subdir) or "")

    cfg.raw_pattern = str(g("input.file_pattern", g("input.raw_file_pattern", cfg.raw_pattern)))
    cfg.polar_pattern = str(g("input.polar_file_pattern", cfg.polar_pattern))
    cfg.polar_recursive = _as_bool(
        g("input.polar_recursive", cfg.polar_recursive), cfg.polar_recursive)
    cfg.encoding = str(g("input.encoding", cfg.encoding))
    cfg.delimiter = str(g("input.delimiter", cfg.delimiter))
    cfg.timestamp_column = str(g("input.timestamp_column", cfg.timestamp_column))
    cfg.timestamp_unit = str(g("input.timestamp_unit", cfg.timestamp_unit)).strip().lower()

    ppg = g("input.ppg_channels", cfg.ppg_channels)
    if isinstance(ppg, str):
        ppg = [ppg]
    if isinstance(ppg, list) and ppg:
        cfg.ppg_channels = [str(x) for x in ppg]
    acc = g("input.acc_columns", cfg.acc_columns)
    if isinstance(acc, list) and len(acc) == 3:
        cfg.acc_columns = [str(x) for x in acc]

    cfg.packet_rows = int(g("input.packet_rows", cfg.packet_rows))
    cfg.nominal_fs = float(
        g("input.sample_rate_hz", g("input.nominal_sample_rate_hz", cfg.nominal_fs)))
    cfg.write_preprocessed_data = _as_bool(
        g("input.write_preprocessed_data", g("input.write_normalized_raw",
                                             cfg.write_preprocessed_data)),
        cfg.write_preprocessed_data)
    cfg.polar_required = _as_bool(
        g("matching.polar_required", cfg.polar_required), cfg.polar_required)
    cfg.max_pair_offset_s = float(
        g("matching.max_pair_offset_sec", cfg.max_pair_offset_s))

    cfg.win_sec = float(g("windows.window_sec", cfg.win_sec))
    cfg.hop_sec = float(g("windows.step_sec", cfg.hop_sec))

    cfg.hr_lo_bpm = float(g("window_checks.hr_lo_bpm", cfg.hr_lo_bpm))
    cfg.hr_hi_bpm = float(g("window_checks.hr_hi_bpm", cfg.hr_hi_bpm))
    band_lo = g("window_checks.band_lo_hz", None)
    band_hi = g("window_checks.band_hi_hz", None)
    cfg.band_lo_hz = (float(band_lo) if band_lo is not None
                      else max(0.3, cfg.hr_lo_bpm / 60.0 * 0.75))
    cfg.band_hi_hz = (float(band_hi) if band_hi is not None
                      else min(5.0, cfg.hr_hi_bpm / 60.0 * 1.25))

    for field_name in (
        "acdc_min", "flat_frac_max", "acc_std_min_mg", "acc_std_max_mg",
        "coh_max_warn", "cohat_warn", "gait_frac_warn", "hr_ratio_warn",
        "hr_snr_warn", "spec_entropy_warn", "motion_threshold",
        "hf_noise_ratio_warn", "impulse_motion_max_mg",
        "impulse_spike_count_warn", "impulse_warn_frac", "impulse_fail_frac",
    ):
        val = g(f"window_checks.{field_name}", None)
        if val is None and field_name == "spec_entropy_warn":
            # 兼容更易读的旧配置字段名 spectral_entropy_warn
            val = g("window_checks.spectral_entropy_warn", None)
        if val is not None:
            setattr(cfg, field_name, float(val))

    for field_name in (
        "min_duration_s", "min_polar_cov", "max_abs_offset_s",
        "max_clock_jump_s", "max_missing_packet_frac", "fs_tolerance_frac",
    ):
        val = g(f"file_checks.{field_name}", None)
        if val is not None:
            setattr(cfg, field_name, float(val))

    for field_name in (
        "bad_window_frac_warn", "bad_window_frac_fail",
        "spec_flat_frac_warn", "hr_weak_frac_warn",
    ):
        val = g(f"summary_checks.{field_name}", None)
        if val is not None:
            setattr(cfg, field_name, float(val))

    for field_name in (
        "completeness_unusable_pct", "ppg_usable_score", "acc_usable_score",
        "grade_excellent", "grade_good", "grade_attention",
        "freeze_min_s", "freeze_warn_s", "freeze_fail_s",
    ):
        val = g(f"quality.{field_name}", None)
        if val is not None:
            setattr(cfg, field_name, float(val))

    cfg.make_plots = _as_bool(g("report.make_plots", cfg.make_plots), cfg.make_plots)
    max_records = g("input.max_records", g("input.max_folders", None))
    if max_records is not None:
        cfg.max_records = int(max_records)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class RawData:
    path: str
    green: np.ndarray
    acc: np.ndarray                  # 三轴加速度数据，形状为 (N, 3)
    sample_t: np.ndarray             # 每行的 Unix 时间戳（秒，浮点数）
    packet_t: np.ndarray             # 每个数据包的 Unix 时间戳（毫秒，float64）
    packet_seq: np.ndarray
    packet_rows: int
    n_rows: int
    n_packets: int
    fs_measured: float
    duration_s: float
    t0: float
    t1: float
    time_format_input: str = ""      # 原始文件时间戳格式
    time_format_used: str = ""       # 归一化后的时间戳格式
    time_normalized: bool = False
    preprocessed_path: str = ""
    temp: Optional[np.ndarray] = None
    temp_col: Optional[str] = None
    issues: List[Dict[str, Any]] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)
    timestamp_diag: Optional[Dict[str, Any]] = None


@dataclass
class PolarData:
    path: str
    t: np.ndarray                    # 相对起始时刻的秒数
    hr: np.ndarray                   # 填充后的心率，单位 bpm（仅用于对齐/统计）
    start_epoch: Optional[float]     # 起始时刻的 Unix 时间戳（秒，北京时间 UTC+8）
    duration_s: float
    hr_raw: Optional[np.ndarray] = None   # 原始 HR（保留缺失/0，供预处理输出）
    issues: List[Dict[str, Any]] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Record:
    folder: str
    firmware_checks: Optional[List[Dict[str, Any]]] = field(default=None, init=False)
    raw_path: Optional[str] = None
    polar_path: Optional[str] = None
    pair_offset_s: Optional[float] = None   # 原始文件名时间 - Polar 起点（秒）
    raw: Optional[RawData] = None
    polar: Optional[PolarData] = None
    issues: List[Dict[str, Any]] = field(default_factory=list)
    windows: Optional[pd.DataFrame] = None
    summary: Dict[str, Any] = field(default_factory=dict)
    status: str = "FAIL"
    tier: str = "C"


# ---------------------------------------------------------------------------
# 原始文件解析
# ---------------------------------------------------------------------------

def detect_timestamp_unit(t: np.ndarray, configured: str = "auto") -> str:
    """
    判断 time 列的存储方式：
      - unix_milliseconds：每行已经是完整 epoch 毫秒（图 2）
      - unix_seconds：每行是完整 epoch 秒（兼容少量旧文件）
      - split_64bit：64 位毫秒时间戳被拆成相邻两行的高/低 32 位（图 1）

    自动模式不能只看数值大小：拆分格式的低 32 位也可能达到 4e9。因此先用
    中位数判断 epoch 毫秒，再检查“数值大多单调不减”来判断 epoch 秒，否则按
    拆分格式处理。
    """
    mode = (configured or "auto").strip().lower()
    if mode in ("split", "split_64bit", "hi_lo", "high_low"):
        return "split_64bit"
    if mode in ("unix_milliseconds", "epoch_ms", "ms", "milliseconds"):
        return "unix_milliseconds"
    if mode in ("unix_seconds", "epoch_s", "s", "seconds"):
        return "unix_seconds"

    a = np.asarray(t, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return "split_64bit"
    med = float(np.median(np.abs(a)))
    if med > 1e11:
        return "unix_milliseconds"
    if med > 1e8:
        d = np.diff(a)
        neg_frac = float(np.mean(d < 0)) if d.size else 0.0
        if neg_frac < 0.01:
            return "unix_seconds"
    return "split_64bit"


def combine_split_timestamps(t: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    等价于 process_ppg.py：把相邻两行的高/低 32 位拼成 64 位 epoch 毫秒，
    并写回这两行。返回（归一化后的时间列，未配对的尾行数）。
    """
    t = np.asarray(t, dtype=np.float64)
    n = len(t)
    out = t.copy()
    hi = t[0::2]
    lo = t[1::2]
    m = min(len(hi), len(lo))
    if m:
        full = hi[:m] * (2.0 ** 32) + lo[:m]
        out[0:2 * m:2] = full
        out[1:2 * m:2] = full
    return out, n - 2 * m


def normalize_time_values(t: np.ndarray, cfg: QCConfig,
                          issues: List[Dict[str, Any]]) -> Tuple[np.ndarray, str]:
    """
    在读取原始 CSV 后、任何 DSP 之前统一时间戳。

    如果检测到拆分格式，就在内存中完成 process_ppg.py 的合并逻辑；如果文件
    已经是完整 epoch 毫秒（图 2），则不做任何转换。原始文件永不修改。
    """
    unit = detect_timestamp_unit(t, cfg.timestamp_unit)
    if unit == "split_64bit":
        t_full, unpaired = combine_split_timestamps(t)
        if unpaired:
            issues.append(dict(
                level="INFO", code="TIME_SPLIT_TAIL",
                msg=f"时间戳合并时末尾有 {unpaired} 行未配对，保持原值"))
        return t_full, unit
    if unit == "unix_seconds":
        return np.asarray(t, dtype=np.float64) * 1000.0, unit
    return np.asarray(t, dtype=np.float64), unit


def write_preprocessed_raw(df: pd.DataFrame, t_ms: np.ndarray, source_path: str,
                           cfg: QCConfig,
                           issues: List[Dict[str, Any]]) -> str:
    """把预处理后的原始戒指 CSV 写到 preprocess_data/raw/，返回新路径。"""
    pre_dir = os.path.join(cfg.preprocess_dir or
                           os.path.join(cfg.out_dir, "preprocess_data"), "raw")
    os.makedirs(pre_dir, exist_ok=True)
    out_path = os.path.join(pre_dir, os.path.basename(source_path))
    if os.path.abspath(out_path) == os.path.abspath(source_path):
        issues.append(dict(level="WARN", code="PREPROCESS_RAW_PATH",
                           msg="预处理输出会覆盖源文件，已跳过"))
        return ""
    try:
        d = df.copy()
        n = min(len(d), len(t_ms))
        d.iloc[:n, d.columns.get_loc(cfg.timestamp_column)] = np.rint(
            t_ms[:n]).astype(np.int64)
        d.to_csv(out_path, index=False, encoding="utf-8-sig")
    except Exception as exc:
        issues.append(dict(level="WARN", code="PREPROCESS_RAW_WRITE",
                           msg=f"无法写出预处理后的原始数据：{exc}"))
        return ""
    return out_path


def write_preprocessed_polar(polar: PolarData, source_path: str, cfg: QCConfig,
                             issues: List[Dict[str, Any]]) -> str:
    """把 Polar 金标准整理为统一列并写到 preprocess_data/polar/。"""
    pre_dir = os.path.join(cfg.preprocess_dir or
                           os.path.join(cfg.out_dir, "preprocess_data"), "polar")
    os.makedirs(pre_dir, exist_ok=True)
    out_path = os.path.join(pre_dir, os.path.basename(source_path))
    if os.path.abspath(out_path) == os.path.abspath(source_path):
        issues.append(dict(level="WARN", code="PREPROCESS_POLAR_PATH",
                           msg="Polar 预处理输出会覆盖源文件，已跳过"))
        return ""
    try:
        hr_raw = polar.hr_raw if polar.hr_raw is not None else polar.hr
        n = min(len(polar.t), len(polar.hr), len(hr_raw))
        t = np.asarray(polar.t[:n], dtype=np.float64)
        if polar.start_epoch is not None:
            epoch_ms = (polar.start_epoch + t) * 1000.0
        else:
            epoch_ms = np.full(n, np.nan)
        d = pd.DataFrame({
            "time_s": t,
            "epoch_ms": pd.Series(epoch_ms, dtype="float64").round().astype("Int64"),
            "hr_bpm": np.asarray(polar.hr[:n], dtype=np.float64),
            "hr_raw": np.asarray(hr_raw[:n], dtype=np.float64),
            "hr_valid": (np.isfinite(hr_raw[:n]) & (hr_raw[:n] > 0)).astype(int),
        })
        d.to_csv(out_path, index=False, encoding="utf-8-sig")
    except Exception as exc:
        issues.append(dict(level="WARN", code="PREPROCESS_POLAR_WRITE",
                           msg=f"无法写出预处理后的 Polar 数据：{exc}"))
        return ""
    return out_path


def firmware_precheck(path, cfg):
    """Check exported RAW values before trimming, interpolation or packet grouping."""
    import csv

    rules = {}
    for names, lo, hi, unit in [
        (list(cfg.ppg_channels) + ["green", "red", "ired", "red_data", "ambient_after_red",
         "ir_data", "ambient_after_ir", "red_ambient", "ir_ambient"], -2097152, 2097151, "ADC"),
        (list(cfg.acc_columns) + ["acc_x", "acc_y", "acc_z"], -8000, 8000, "mg"),
        (["temp", "temperature"], 0, 65535, "0.01°C"),
        (["seq", "data_seq"], 0, 255, "包序号"),
    ]:
        rules.update({name.lower(): (lo, hi, unit) for name in names})
    with open(path, newline="", encoding=cfg.encoding) as stream:
        reader = csv.reader(stream, delimiter=cfg.delimiter)
        header = next((row for row in reader if row), [])
        columns = [(i, name, rules[name.strip().lower()]) for i, name in enumerate(header)
                   if name.strip().lower() in rules]
        ranges = {name: [] for _, name, _ in columns}
        last = reader.line_num
        for row in reader:
            start, last = last + 1, reader.line_num
            if not row:
                continue
            for i, name, (lo, hi, _) in columns:
                try:
                    value = float(row[i])
                    if value.is_integer() and lo <= value <= hi:
                        continue
                except (IndexError, ValueError):
                    pass
                spans = ranges[name]
                if spans and spans[-1][1] == start - 1:
                    spans[-1][1] = last
                else:
                    spans.append([start, last])
    return [dict(signal=name, expected=f"{lo}～{hi}（{unit}，整数）", rows=ranges[name],
                 quality_level=1) for _, name, (lo, hi, unit) in columns]


def _empty_time_audit_diag(kind: str = "") -> Dict[str, Any]:
    return dict(
        kind=kind,
        t_step_s=np.array([], dtype=np.float64),
        dt_ms=np.array([], dtype=np.float64),
        gap_mask=np.array([], dtype=bool),
        t_cum_s=np.array([], dtype=np.float64),
        cum_lost_s=np.array([], dtype=np.float64),
        base_dt_ms=np.nan,
        gap_threshold_ms=np.nan,
    )


def _time_audit_from_csv_times(t_ms: np.ndarray, nominal_fs: float,
                               gap_threshold_s: float = 1.0
                               ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """按实际 CSV 时间戳估计缺失时间；仅把相邻间隔 > gap_threshold_s 视为缺口。"""
    t = np.asarray(t_ms, dtype=np.float64)
    n = len(t)
    fs = float(nominal_fs or 100.0)
    thr_s = max(0.0, float(gap_threshold_s if gap_threshold_s is not None else 1.0))
    if n < 2:
        return (dict(missing_samples=0, time_loss_s=0.0, time_loss_frac=0.0,
                     time_gap_count=0, time_short_gap_count=0,
                     time_gap_max_s=0.0),
                _empty_time_audit_diag("csv"))
    rel_s = (t - t[0]) / 1000.0
    dt_ms = np.diff(t)
    pos = dt_ms[np.isfinite(dt_ms) & (dt_ms > 0)]
    base_ms = float(np.median(pos)) if pos.size else 1000.0 / fs
    base_s = base_ms / 1000.0
    dt_s = dt_ms / 1000.0
    pos_mask = np.isfinite(dt_s) & (dt_s > 0)
    gap_mask = pos_mask & (dt_s > thr_s)
    short_mask = pos_mask & (dt_s > max(base_s * 1.5, base_s + 1e-6)) & (~gap_mask)
    extra_s = np.where(gap_mask, dt_s - base_s, 0.0)
    time_loss_s = float(np.sum(extra_s))
    gap_count = int(np.sum(gap_mask))
    short_gap_count = int(np.sum(short_mask))
    max_gap_s = float(np.max(dt_s[gap_mask] - base_s)) if gap_count else 0.0
    missing_samples = int(round(time_loss_s * fs))
    time_loss_frac = missing_samples / max(1.0, n + missing_samples)
    stats = dict(
        missing_samples=missing_samples,
        time_loss_s=time_loss_s,
        time_loss_frac=time_loss_frac,
        time_gap_count=gap_count,
        time_short_gap_count=short_gap_count,
        time_gap_max_s=max_gap_s,
        timestamp_span_s=float((t[-1] - t[0] + base_ms) / 1000.0)
        if np.isfinite(t[-1]) and np.isfinite(t[0]) else None,
    )
    dt_plot = dt_ms.astype(np.float64, copy=True)
    dt_plot[~(dt_plot > 0)] = np.nan
    cum_lost_s = np.r_[0.0, np.cumsum(extra_s)]
    diag = dict(
        kind="csv",
        t_step_s=rel_s[1:],
        dt_ms=dt_plot,
        gap_mask=gap_mask,
        t_cum_s=rel_s,
        cum_lost_s=cum_lost_s,
        base_dt_ms=base_ms,
        gap_threshold_ms=thr_s * 1000.0,
        gap_threshold_s=thr_s,
        short_gap_count=short_gap_count,
        duplicate_or_zero_steps=int(np.sum(np.isfinite(dt_ms) & (dt_ms <= 0))),
    )
    return stats, diag


def _time_audit_from_packed(df: pd.DataFrame, nominal_fs: float,
                            gap_threshold_s: float = 1.0
                            ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """按 .dat/.bin 每行的 seq（mod 256 样本序号）估计缺失；仅 >gap_threshold_s 计为缺口。"""
    fs = float(nominal_fs or 100.0)
    thr_s = max(0.0, float(gap_threshold_s if gap_threshold_s is not None else 1.0))
    if "_seq" not in df.columns or len(df) < 2:
        return (dict(missing_samples=0, time_loss_s=0.0, time_loss_frac=0.0,
                     time_gap_count=0, time_short_gap_count=0,
                     time_gap_max_s=0.0),
                _empty_time_audit_diag("packed"))
    seq = pd.to_numeric(df["_seq"], errors="coerce").to_numpy(dtype=np.float64)
    n = len(seq)
    dseq = np.mod(np.diff(seq), 256.0)
    # 正常相邻样本 seq +1；2..127 表示中间缺了 dseq-1 个样本。
    missing_mask = (dseq > 1.0) & (dseq < 128.0)
    steps = np.ones(n - 1, dtype=np.float64)
    steps[missing_mask] = dseq[missing_mask]
    dt_s = steps / fs
    gap_mask = missing_mask & (dt_s > thr_s)
    short_mask = missing_mask & (~gap_mask)
    lost_steps = np.where(gap_mask, steps - 1.0, 0.0)
    missing_samples = int(round(float(np.sum(lost_steps))))
    time_loss_s = missing_samples / fs
    time_loss_frac = missing_samples / max(1.0, n + missing_samples)
    gap_count = int(np.sum(gap_mask))
    short_gap_count = int(np.sum(short_mask))
    max_gap_s = float(np.max(lost_steps) / fs) if gap_count else 0.0
    pos = np.r_[0.0, np.cumsum(steps)]
    t_rel_s = pos / fs
    dt_ms = dt_s * 1000.0
    cum_lost_s = np.r_[0.0, np.cumsum(lost_steps)] / fs
    stats = dict(
        missing_samples=missing_samples,
        time_loss_s=time_loss_s,
        time_loss_frac=time_loss_frac,
        time_gap_count=gap_count,
        time_short_gap_count=short_gap_count,
        time_gap_max_s=max_gap_s,
        timestamp_span_s=float((float(pos[-1]) + 1.0) / fs)
        if len(pos) else None,
    )
    if "_packseq" in df.columns:
        ps = pd.to_numeric(df["_packseq"], errors="coerce").to_numpy(dtype=np.float64)
        if len(ps) == n:
            dps = np.diff(ps)
            miss_pkt = float(np.nansum(np.where(dps > 1, dps - 1, 0)))
            seen_pkts = len(np.unique(ps[np.isfinite(ps)]))
            stats["missing_packets"] = int(round(miss_pkt))
            stats["missing_packet_frac"] = float(miss_pkt / max(1.0, seen_pkts + miss_pkt))
    diag = dict(
        kind="packed",
        t_step_s=t_rel_s[1:],
        dt_ms=dt_ms,
        gap_mask=gap_mask,
        t_cum_s=t_rel_s,
        cum_lost_s=cum_lost_s,
        base_dt_ms=1000.0 / fs,
        gap_threshold_ms=thr_s * 1000.0,
        gap_threshold_s=thr_s,
        short_gap_count=short_gap_count,
        duplicate_seq_steps=int(np.sum(dseq == 0)),
        ambiguous_seq_steps=int(np.sum(dseq >= 128.0)),
    )
    return stats, diag


def slice_timestamp_audit(diag: Optional[Dict[str, Any]], i0: int, i1: int,
                          fs: float, gap_threshold_s: float = 1.0
                          ) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[float]]:
    """按行切片 [i0:i1] 重新计算时间戳丢失指标，并生成切片后的画图 diag。"""
    fs = float(fs or 100.0)
    thr_s = max(0.0, float(gap_threshold_s if gap_threshold_s is not None else 1.0))
    diag = diag or {}
    t_cum = np.asarray(diag.get("t_cum_s", []), dtype=np.float64)
    n_all = len(t_cum)
    if n_all == 0 or i1 <= i0 or i1 > n_all:
        return {}, {}, None
    t_seg = t_cum[i0:i1] - t_cum[i0]
    n = len(t_seg)
    base_ms = diag.get("base_dt_ms", 1000.0 / fs)
    try:
        base_ms = float(base_ms)
    except (TypeError, ValueError):
        base_ms = 1000.0 / fs
    if not np.isfinite(base_ms) or base_ms <= 0:
        base_ms = 1000.0 / fs
    dt_full = diag.get("dt_ms")
    if dt_full is not None and len(dt_full) >= max(0, i1 - 1):
        dt_ms_seg = np.asarray(dt_full[i0:i1 - 1], dtype=np.float64)
    elif n > 1:
        dt_ms_seg = np.diff(t_seg) * 1000.0
    else:
        dt_ms_seg = np.array([], dtype=np.float64)
    base_s = base_ms / 1000.0
    dt_s = dt_ms_seg / 1000.0
    pos_mask = np.isfinite(dt_s) & (dt_s > 0)
    gap_mask = pos_mask & (dt_s > thr_s)
    short_mask = pos_mask & (dt_s > max(base_s * 1.5, base_s + 1e-6)) & (~gap_mask)
    extra_s = np.where(gap_mask, dt_s - base_s, 0.0)
    time_loss_s = float(np.sum(extra_s))
    gap_count = int(np.sum(gap_mask))
    short_count = int(np.sum(short_mask))
    max_gap_s = float(np.max(dt_s[gap_mask] - base_s)) if gap_count else 0.0
    missing_samples = int(round(time_loss_s * fs))
    time_loss_frac = missing_samples / max(1.0, n + missing_samples)
    qc_span = float(t_seg[-1] + 1.0 / fs)
    stats = dict(
        missing_samples=missing_samples,
        time_loss_s=time_loss_s,
        time_loss_frac=time_loss_frac,
        time_gap_count=gap_count,
        time_short_gap_count=short_count,
        time_gap_max_s=max_gap_s,
        timestamp_span_s=qc_span,
    )
    cum_lost_s = np.r_[0.0, np.cumsum(extra_s)]
    diag_seg = dict(
        kind=diag.get("kind", ""),
        t_step_s=t_seg[1:],
        dt_ms=dt_ms_seg.copy(),
        gap_mask=gap_mask.copy(),
        t_cum_s=t_seg,
        cum_lost_s=cum_lost_s,
        base_dt_ms=base_ms,
        gap_threshold_ms=thr_s * 1000.0,
        gap_threshold_s=thr_s,
        short_gap_count=short_count,
    )
    return stats, diag_seg, qc_span


def _packed_frame_to_raw(df: pd.DataFrame, source: str,
                         raw_format: str, cfg: QCConfig) -> RawData:
    """把 .dat/.bin 解出的包数据转成临时 CSV，复用现有 CSV 读取/质检逻辑。"""
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, encoding="utf-8", newline="",
    )
    try:
        with tmp as fh:
            df.to_csv(fh, index=False)
        raw = load_raw(tmp.name, cfg)
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
    raw.path = source
    raw.stats["raw_format"] = raw_format
    raw.stats["source_file"] = os.path.basename(source)
    # 用包内 seq/unix 重新计算时间丢失；临时 CSV 的连续时间网格会掩盖缺口。
    # 注意：load_raw 会丢弃末尾不足一个 packet 的行，audit 必须与 raw 实际保留的样本行对齐。
    try:
        used = len(raw.green)
    except Exception:
        used = len(df)
    df_used = df.iloc[:used] if used < len(df) else df
    audit_stats, audit_diag = _time_audit_from_packed(
        df_used, cfg.nominal_fs,
        gap_threshold_s=float(getattr(cfg, "time_gap_threshold_s", 1.0)))
    raw.stats.update(audit_stats)
    raw.timestamp_diag = audit_diag
    return raw


def _parse_dat_file(path: str) -> pd.DataFrame:
    """解析 localfile[...].txt.dat 的 key:value 文本包。"""
    rows = []
    with open(path, "r", encoding="utf-8-sig", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line or "ppg:" not in line:
                continue
            fields = {}
            for part in line.strip(";").split(";"):
                if ":" in part:
                    key, value = part.split(":", 1)
                    fields[key.strip()] = value.strip()
            try:
                rows.append((
                    int(float(fields.get("packseq", 0))),
                    int(float(fields.get("seq", 0))),
                    int(float(fields["unix"])),
                    int(float(fields["ppg"])),
                    int(float(fields.get("x", 0))),
                    int(float(fields.get("y", 0))),
                    int(float(fields.get("z", 0))),
                ))
            except Exception:
                continue
    if not rows:
        raise ValueError(f".dat 中没有可解析的 PPG 包：{path}")
    n = len(rows)
    unix0 = float(rows[0][2])
    t_ms = unix0 * 1000.0 + np.arange(n, dtype=np.float64) * 10.0
    return pd.DataFrame({
        "time": t_ms,
        "green": [r[3] for r in rows],
        "accX": [r[4] for r in rows],
        "accY": [r[5] for r in rows],
        "accZ": [r[6] for r in rows],
        "_packseq": [r[0] for r in rows],
        "_seq": [r[1] for r in rows],
        "_unix": [r[2] for r in rows],
    })


def _parse_bin_file(path: str) -> pd.DataFrame:
    """解析 15-byte 二进制包：<B seq><I unix><I ppg><h x><h y><h z>。"""
    data = Path(path).read_bytes()
    if len(data) % 15 != 0:
        raise ValueError(f".bin 大小不是 15 字节整数倍：{len(data)}")
    rows = list(struct.iter_unpack("<BIIhhh", data))
    if not rows:
        raise ValueError(f".bin 为空：{path}")
    n = len(rows)
    unix0 = float(rows[0][1])
    t_ms = unix0 * 1000.0 + np.arange(n, dtype=np.float64) * 10.0
    return pd.DataFrame({
        "time": t_ms,
        "green": [r[2] for r in rows],
        "accX": [r[3] for r in rows],
        "accY": [r[4] for r in rows],
        "accZ": [r[5] for r in rows],
        "_seq": [r[0] for r in rows],
        "_unix": [r[1] for r in rows],
    })


def load_raw(path: str, cfg: QCConfig) -> RawData:
    # 读取并检查一个原始记录。CSV 走原逻辑；.dat/.bin 先解析成同列临时 CSV。
    suffix = os.path.splitext(str(path))[1].lower()
    if suffix in (".dat", ".bin"):
        df = _parse_dat_file(path) if suffix == ".dat" else _parse_bin_file(path)
        return _packed_frame_to_raw(df, str(path), suffix.lstrip("."), cfg)

    issues: List[Dict[str, Any]] = []
    df = pd.read_csv(path, encoding=cfg.encoding, sep=cfg.delimiter)
    ppg_col = cfg.ppg_channels[0] if cfg.ppg_channels else "green"
    required = [cfg.timestamp_column, ppg_col] + list(cfg.acc_columns)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"原始 CSV 缺少列：{missing}；实际列：{list(df.columns)}")

    n_rows = len(df)
    if n_rows == 0:
        raise ValueError("原始 CSV 没有数据行")

    packet_rows = int(cfg.packet_rows)
    # 根据 seq 连续值的分组长度推断每个数据包的行数；允许少量偏差。
    # 没有 seq 列或 seq 全为常数时，直接使用配置的 packet_rows。
    seq_available = "seq" in df.columns
    if seq_available:
        seq_all = pd.to_numeric(df["seq"], errors="coerce").values
    else:
        seq_all = np.full(n_rows, np.nan)
    seq_unique = np.unique(seq_all[np.isfinite(seq_all)]) if seq_available else np.array([])
    if seq_unique.size > 1:
        changes = np.where(np.diff(seq_all) != 0)[0] + 1
        runs = np.diff(np.r_[0, changes, n_rows])
        if len(runs):
            mode_run = int(pd.Series(runs).mode().iloc[0])
            if mode_run > 0:
                packet_rows = mode_run
    if packet_rows <= 1:
        packet_rows = int(cfg.packet_rows)

    n_packets = n_rows // packet_rows
    if n_packets < 2:
        raise ValueError(f"数据包太少：行数={n_rows}，每包行数={packet_rows}")
    used = n_packets * packet_rows
    if used != n_rows:
        issues.append(dict(level="WARN", code="RAW_TRAILING_ROWS",
                           msg=f"末尾有 {n_rows - used} 行不足一个完整数据包"))

    d = df.iloc[:used].copy()
    green = pd.to_numeric(d[ppg_col], errors="coerce").values.astype(np.float64)
    acc = np.column_stack([
        pd.to_numeric(d[c], errors="coerce").values for c in cfg.acc_columns
    ]).astype(np.float64)

    # 时间戳统一：拆分 64 位 -> 完整 epoch 毫秒；完整 epoch 毫秒则原样保留。
    t_series = pd.to_numeric(d[cfg.timestamp_column], errors="coerce")
    n_bad_time = int(t_series.isna().sum())
    if n_bad_time:
        issues.append(dict(level="WARN", code="RAW_TIME_NAN",
                           msg=f"{n_bad_time}/{used} 个时间戳不是数值，已用相邻值填充"))
    t_numeric = t_series.ffill().bfill().fillna(0.0).values.astype(np.float64)
    t_full, time_format_input = normalize_time_values(t_numeric, cfg, issues)
    csv_audit_stats, csv_audit_diag = _time_audit_from_csv_times(
        t_full, cfg.nominal_fs,
        gap_threshold_s=float(getattr(cfg, "time_gap_threshold_s", 1.0)))
    finite_t = t_full[np.isfinite(t_full)]
    if finite_t.size == 0:
        raise ValueError("时间戳归一化后没有有效值")
    t_median_ms = float(np.median(finite_t))
    if not (1e11 <= t_median_ms <= 4e12):
        issues.append(dict(
            level="WARN", code="TIME_RANGE",
            msg=f"时间戳中位数 {t_median_ms:.0f} 不是合理的 Unix 毫秒时间，"
                f"请检查 input.timestamp_unit"))

    time_normalized = time_format_input != "unix_milliseconds"
    preprocessed_path = ""
    if cfg.write_preprocessed_data:
        preprocessed_path = write_preprocessed_raw(df, t_full, path, cfg, issues)

    # 温度通道为可选项；只保留数值供参考，不做任何状态判定。
    temp_col = None
    for c in d.columns:
        if re.search(r"temp|温度", str(c), re.I):
            temp_col = str(c)
            break
    temp = None
    if temp_col is not None:
        temp = pd.to_numeric(d[temp_col], errors="coerce").values.astype(np.float64)

    # 数据包时间戳：无论原始格式如何，归一化后包起始行都保存完整 epoch 毫秒。
    pkt_rows = np.arange(n_packets) * packet_rows
    packet_t_ms = t_full[pkt_rows].astype(np.float64)

    if seq_unique.size > 1:
        packet_seq = seq_all[pkt_rows]
    else:
        packet_seq = np.arange(n_packets, dtype=np.float64)
    packet_seq = np.asarray(packet_seq, dtype=np.float64)

    # 包时间用于周期、丢包和起点判断；逐样本时间由起点和实测 fs 重建。
    dt_pkt = np.diff(packet_t_ms) / 1000.0
    dt_pkt_pos = dt_pkt[np.isfinite(dt_pkt) & (dt_pkt > 0)]
    if dt_pkt_pos.size == 0:
        raise ValueError("数据包时间戳不是递增的")

    # 检查重复、反向和大幅时间跳变
    n_zero = int(np.sum(dt_pkt == 0))
    n_neg = int(np.sum(dt_pkt < 0))
    large = dt_pkt > max(0.25, cfg.max_clock_jump_s)
    n_large = int(np.sum(large))
    if n_zero:
        issues.append(dict(level="INFO", code="TS_DUP",
                           msg=f"{n_zero} 个数据包时间戳重复（时钟量化）"))
    if n_neg:
        issues.append(dict(level="WARN", code="TS_REVERSED",
                           msg=f"{n_neg} 个数据包时间戳出现负步进"))

    # 丢包比例直接由 seq 跳变计算，供 max_missing_packet_frac 判定使用。
    seq_diff = np.diff(packet_seq)
    missing_packets = 0
    seq_resets = 0
    for sd in seq_diff:
        if not np.isfinite(sd):
            continue
        sd_i = int(round(sd))
        if sd_i < -200:
            # seq 是 uint8，255 -> 0 的回绕不是异常
            continue
        if sd_i > 1:
            missing_packets += sd_i - 1
        elif sd_i < 0:
            seq_resets += 1
    missing_packet_frac = missing_packets / max(1.0, float(n_packets + missing_packets))
    if missing_packets:
        issues.append(dict(level="INFO", code="PKT_LOSS",
                           msg=f"根据 seq 跳变推断约 {missing_packets} 个数据包丢失"
                               f"（占预期数据包 {missing_packet_frac*100:.3f}%）"))
    if seq_resets:
        issues.append(dict(level="INFO", code="SEQ_RESET",
                           msg=f"seq 出现 {seq_resets} 次回退/重置"))

    clock_jumps = 0
    for i in np.where(large)[0]:
        sd = seq_diff[i] if i < len(seq_diff) else 1.0
        sd_i = int(round(sd)) if np.isfinite(sd) else 1
        if sd_i <= 1:
            clock_jumps += 1
    if clock_jumps:
        issues.append(dict(level="INFO", code="CLOCK_JUMP",
                           msg=f"{clock_jumps} 个时间戳步长 > {cfg.max_clock_jump_s}s "
                               f"且 seq 连续（时钟跳变，不是样本丢失）"))

    # 实测样本数等于行数；时间跨度为最后一个包起点减去第一个包起点，再加一个包的时长。
    # 包时长由正向时间间隔的中位数（包周期）推算。
    pkt_period = float(np.median(dt_pkt_pos))
    span_s = (packet_t_ms[-1] - packet_t_ms[0]) / 1000.0 + pkt_period
    if span_s <= 0:
        span_s = n_rows / cfg.nominal_fs
    fs_measured = n_rows / span_s
    if not np.isfinite(fs_measured) or fs_measured <= 0:
        raise ValueError("无法估计采样率")

    # 每行样本时间 = 起始时间 + 实测采样率网格。时间戳只有 125 ms 分辨率，
    # 不能直接按 packet 时间逐包拼接（重复时间戳会让 sample_t 倒退）；这里用
    # 行号和实测 fs 重建均匀网格，packet 时间只用于起点、时长和丢包判断。
    t0 = float(packet_t_ms[0] / 1000.0)
    sample_t = t0 + np.arange(used, dtype=np.float64) / fs_measured
    t1 = float(sample_t[-1])

    # 基本信号统计
    valid_green = np.isfinite(green)
    if not valid_green.all():
        issues.append(dict(level="WARN", code="RAW_NAN",
                           msg=f"{int((~valid_green).sum())} 个 PPG 样本不是有限值"))
    # 质量评分用的文件级统计
    ppg_nan_frac = float(np.mean(~np.isfinite(green))) if len(green) else 1.0
    acc_nan_frac = float(np.mean(~np.isfinite(acc))) if acc.size else 1.0
    if np.isfinite(green).any():
        g_valid = green[np.isfinite(green)]
        saturation_frac = float(np.mean(g_valid >= g_valid.max() - 1e-9))
    else:
        saturation_frac = 1.0

    # ACC 冻结检测：三轴同时完全不变，且持续超过 freeze_min_s
    freeze_frac = 0.0
    freeze_max_s = 0.0
    if len(acc) > 1:
        d_acc = np.max(np.abs(np.diff(acc, axis=0)), axis=1)
        frozen = np.isfinite(d_acc) & (d_acc <= 1e-12)
        # 找到连续 frozen 段
        edges = np.diff(np.r_[0, frozen.astype(np.int8), 0])
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        lengths = ends - starts
        if lengths.size:
            freeze_max_s = float(lengths.max()) / fs_measured
            min_len = max(2, int(round(cfg.freeze_min_s * fs_measured)))
            freeze_frac = float(lengths[lengths >= min_len].sum()) / max(1, len(d_acc))

    stats = dict(
        n_rows=int(n_rows),
        n_packets=int(n_packets),
        packet_rows=int(packet_rows),
        packet_period_median_s=finite(pkt_period),
        span_s=finite(span_s),
        fs_measured=finite(fs_measured),
        fs_claimed=finite(cfg.nominal_fs),
        fs_ratio=finite(fs_measured / cfg.nominal_fs) if cfg.nominal_fs else None,
        ppg_nan_frac=finite(ppg_nan_frac),
        acc_nan_frac=finite(acc_nan_frac),
        saturation_frac=finite(saturation_frac),
        freeze_frac=finite(freeze_frac),
        freeze_max_s=finite(freeze_max_s),
        green_min=finite(np.nanmin(green)) if np.isfinite(green).any() else None,
        green_max=finite(np.nanmax(green)) if np.isfinite(green).any() else None,
        green_mean=finite(np.nanmean(green)) if np.isfinite(green).any() else None,
        green_std=finite(np.nanstd(green)) if np.isfinite(green).any() else None,
        green_unique=int(len(np.unique(green[np.isfinite(green)]))) if np.isfinite(green).any() else 0,
        acc_std_mg=[finite(v) for v in np.nanstd(acc, axis=0)] if np.isfinite(acc).any() else [],
        t0_epoch=finite(t0),
        t1_epoch=finite(t1),
        t0_iso=iso(t0),
        t1_iso=iso(t1),
        time_format_input=time_format_input,
        time_format_used="unix_milliseconds",
        time_normalized=bool(time_normalized),
        preprocessed_raw_path=preprocessed_path,
        time_bad_rows=int(n_bad_time),
        missing_packets=int(missing_packets),
        missing_packet_frac=finite(missing_packet_frac),
        n_ts_zero=int(n_zero),
        n_ts_negative=int(n_neg),
        n_ts_large=int(n_large),
        raw_columns=list(df.columns),
        temp_col=temp_col or "",
        temp_nonnull=int(np.isfinite(temp).sum()) if temp is not None else 0,
        temp_min=finite(np.nanmin(temp)) if temp is not None and np.isfinite(temp).any() else None,
        temp_max=finite(np.nanmax(temp)) if temp is not None and np.isfinite(temp).any() else None,
        temp_mean=finite(np.nanmean(temp)) if temp is not None and np.isfinite(temp).any() else None,
        temp_std=finite(np.nanstd(temp)) if temp is not None and np.isfinite(temp).any() else None,
    )
    stats.update(csv_audit_stats)

    # 检查实测采样率与厂家标称值是否相符
    if cfg.nominal_fs > 0:
        ratio = fs_measured / cfg.nominal_fs
        if abs(ratio - 1.0) > cfg.fs_tolerance_frac:
            issues.append(dict(
                level="WARN", code="FS_MISMATCH",
                msg=f"实测采样率 {fs_measured:.2f} Hz 与标称 {cfg.nominal_fs:g} Hz "
                    f"不一致（{ratio:.2f} 倍）；DSP 将使用实测采样率"))

    # 检查直流幅值、饱和和低分辨率信号
    if np.isfinite(green).any():
        g = green[np.isfinite(green)]
        if len(np.unique(g)) < max(10, 0.001 * len(g)):
            issues.append(dict(level="FAIL", code="PPG_LOW_RESOLUTION",
                               msg=f"PPG 通道只有 {len(np.unique(g))} 个不同取值，分辨率过低"))
        sat = float(np.mean(g >= g.max() - 1e-9))
        if sat > 0.01:
            issues.append(dict(level="WARN", code="PPG_SATURATION",
                               msg=f"{sat*100:.1f}% 的样本处于最大值（可能饱和）"))

    return RawData(
        path=path, green=green, acc=acc, sample_t=sample_t,
        packet_t=packet_t_ms, packet_seq=packet_seq, packet_rows=packet_rows,
        n_rows=n_rows, n_packets=n_packets, fs_measured=fs_measured,
        duration_s=float(t1 - t0), t0=t0, t1=t1,
        time_format_input=time_format_input, time_format_used="unix_milliseconds",
        time_normalized=bool(time_normalized), preprocessed_path=preprocessed_path,
        temp=temp, temp_col=temp_col, issues=issues, stats=stats,
        timestamp_diag=csv_audit_diag,
    )


# ---------------------------------------------------------------------------
# Polar 文件解析
# ---------------------------------------------------------------------------

def load_polar(path: str, cfg: Optional[QCConfig] = None) -> PolarData:
    """
    Polar 导出文件格式：
        第 0 行：元数据字段名（Name、Sport、Date、Start time 等）
        第 1 行：元数据内容
        第 2 行：采样数据字段名（Sample rate、Time、HR (bpm) 等）
        第 3 行起：1 Hz 采样数据
    使用 header=2 读取字段名（不要使用 skiprows=1）。
    """
    issues: List[Dict[str, Any]] = []
    enc = cfg.encoding if cfg is not None else "utf-8-sig"
    sep = cfg.delimiter if cfg is not None else ","
    with open(path, encoding=enc, errors="replace") as f:
        lines = f.readlines()
    if len(lines) < 4:
        raise ValueError("Polar 文件少于 4 行")

    meta_cells = [c.strip() for c in lines[1].rstrip("\r\n").split(",")]
    start_dt = None
    # 常见布局包含 Name、Sport、Date、Start time 字段
    for i in range(min(len(meta_cells), 6)):
        dt = parse_dt(meta_cells[i] + " " + meta_cells[i + 1]) if i + 1 < len(meta_cells) else None
        if dt is not None:
            start_dt = dt
            break

    # 文件名按 YYYY-MM-DD_HH-MM-SS 编码起始时间；在元数据无法解析时用作备用，
    # 同时用于和元数据起始时间交叉核对
    fname_dt = None
    m = re.search(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})",
                  os.path.basename(path))
    if m:
        try:
            fname_dt = datetime.strptime(
                f"{m.group(1)} {m.group(2)}:{m.group(3)}:{m.group(4)}",
                "%Y-%m-%d %H:%M:%S")
        except ValueError:
            fname_dt = None
    if start_dt is None and fname_dt is not None:
        start_dt = fname_dt
        issues.append(dict(level="INFO", code="POLAR_TIME_FROM_NAME",
                           msg="Polar 元数据时间无法解析，已从文件名提取起始时间"))
    if start_dt is not None and fname_dt is not None:
        diff = abs((start_dt - fname_dt).total_seconds())
        if diff > 1.0:
            issues.append(dict(level="WARN", code="POLAR_NAME_TIME_MISMATCH",
                               msg=f"Polar 元数据起始时间与文件名相差 {diff:.0f} 秒"))
    if start_dt is None:
        issues.append(dict(level="WARN", code="POLAR_META_TIME",
                           msg="无法从 Polar 元数据或文件名解析起始时间"))

    pol = pd.read_csv(path, header=2, encoding=enc, sep=sep)
    cols = {str(c).strip().lower(): c for c in pol.columns}

    def pick(*names: str) -> Optional[str]:
        for n in names:
            if n.lower() in cols:
                return cols[n.lower()]
        return None

    time_col = pick("Time", "time")
    hr_col = pick("HR (bpm)", "HR", "Heart rate")
    if hr_col is None:
        raise ValueError(f"Polar 文件没有 HR 列；实际列：{list(pol.columns)}")
    if time_col is None:
        raise ValueError(f"Polar 文件没有 Time 列；实际列：{list(pol.columns)}")

    t = np.array([hms_to_sec(v) for v in pol[time_col].values], dtype=np.float64)
    hr_raw = pd.to_numeric(pol[hr_col], errors="coerce").values.astype(np.float64)
    hr = hr_raw.copy()

    n = len(hr)
    n_bad = int(np.sum(~np.isfinite(hr)))
    n_zero = int(np.sum(hr == 0))
    if n_bad:
        issues.append(dict(level="WARN", code="POLAR_HR_NAN",
                           msg=f"Polar 有 {n_bad}/{n} 个 HR 值缺失"))
    if n_zero:
        issues.append(dict(level="WARN", code="POLAR_HR_ZERO",
                           msg=f"Polar 有 {n_zero}/{n} 个 HR 值为 0"))

    # 检查时间轴连续性
    dt = np.diff(t)
    n_gap = int(np.sum(np.abs(dt - 1.0) > 0.01))
    if n_gap:
        issues.append(dict(level="WARN", code="POLAR_TIME_GAP",
                           msg=f"Polar 时间轴有 {n_gap} 个非 1 秒步长"))

    # 为时间对齐暂时填补缺失/无效 HR；hr_raw 保留原值供预处理输出。
    hr_filled = hr.copy()
    hr_for_fill = hr_filled.copy()
    hr_for_fill[hr_for_fill <= 0] = np.nan
    if np.isfinite(hr_for_fill).any():
        idx = np.arange(n)
        good = np.isfinite(hr_for_fill)
        hr_filled = np.interp(idx, idx[good], hr_for_fill[good])

    duration = float(np.nanmax(t) - np.nanmin(t) + 1.0) if n and np.isfinite(t).any() else 0.0
    start_epoch = start_dt.replace(tzinfo=TZ).timestamp() if start_dt else None

    rng = (np.nanmin(hr), np.nanmax(hr)) if np.isfinite(hr).any() else (np.nan, np.nan)
    stats = dict(
        n_samples=int(n),
        start_time=start_dt.strftime("%Y-%m-%d %H:%M:%S") if start_dt else "",
        start_epoch=finite(start_epoch),
        filename_start=fname_dt.strftime("%Y-%m-%d %H:%M:%S") if fname_dt else "",
        name_meta_diff_s=finite(abs((start_dt - fname_dt).total_seconds()))
                          if (start_dt is not None and fname_dt is not None) else None,
        duration_s=finite(duration),
        hr_min=finite(rng[0]),
        hr_max=finite(rng[1]),
        hr_mean=finite(np.nanmean(hr)) if np.isfinite(hr).any() else None,
        hr_nan=int(n_bad),
        hr_zero=int(n_zero),
        time_gaps=int(n_gap),
        columns=list(pol.columns),
    )
    return PolarData(path=path, t=t, hr=hr_filled, start_epoch=start_epoch,
                     duration_s=duration, hr_raw=hr_raw,
                     issues=issues, stats=stats)


# ---------------------------------------------------------------------------
# 原始文件 / Polar 发现与配对（不依赖戒指 HR 结果）
# ---------------------------------------------------------------------------

def _name_datetime(path: str) -> Optional[datetime]:
    """从文件名中提取 YYYYMMDD_HHMMSS 起始时间。"""
    m = re.search(r"(\d{8})_(\d{6})", os.path.basename(path))
    if not m:
        return None
    try:
        return datetime.strptime(f"{m.group(1)}{m.group(2)}", "%Y%m%d%H%M%S")
    except ValueError:
        return None


def raw_time_from_filename(path: str) -> Optional[float]:
    dt = _name_datetime(path)
    return dt.replace(tzinfo=TZ).timestamp() if dt is not None else None


def raw_time_from_file(path: str, cfg: QCConfig) -> Optional[float]:
    """文件名没有时间时，用前几行时间戳推断原始文件起点。"""
    try:
        head = pd.read_csv(path, encoding=cfg.encoding, sep=cfg.delimiter, nrows=4)
        if cfg.timestamp_column not in head.columns:
            return None
        vals = pd.to_numeric(head[cfg.timestamp_column], errors="coerce").dropna().values
        vals = vals.astype(np.float64)
        if vals.size == 0:
            return None
        unit = detect_timestamp_unit(vals, cfg.timestamp_unit)
        if unit == "split_64bit":
            if vals.size < 2:
                return None
            ms = vals[0] * (2.0 ** 32) + vals[1]
        elif unit == "unix_seconds":
            ms = vals[0] * 1000.0
        else:
            ms = vals[0]
        return float(ms) / 1000.0
    except Exception:
        return None


def _natural_key(value: str) -> List[Any]:
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", value)]


def _is_under(path: str, directory: str) -> bool:
    if not directory:
        return False
    try:
        p = os.path.abspath(path)
        d = os.path.abspath(directory)
        return os.path.commonpath([p, d]) == d
    except Exception:
        return False


def collect_polar_files(cfg: QCConfig) -> List[Dict[str, Any]]:
    """
    收集可选的 Polar 文件。polar_dir 可以直接是 flat 的 polar 文件夹，
    也可以是包含多个 polar 子文件夹的根目录（polar_recursive=true）。
    Polar 不存在时返回空列表，不报错。
    """
    entries: List[Dict[str, Any]] = []
    base = cfg.polar_dir
    if not base or not os.path.isdir(base):
        return entries

    # 优先使用 <polar_dir>/polar 这个平铺目录（图 1 的结构），
    # 没有再找 <polar_dir> 下的平铺 CSV，最后才递归找编号子文件夹里的 polar/
    files: List[str] = []
    flat_polar = os.path.join(base, "polar")
    if os.path.isdir(flat_polar):
        files = sorted(glob.glob(os.path.join(flat_polar, cfg.polar_pattern)),
                       key=_natural_key)
    if not files:
        files = sorted(glob.glob(os.path.join(base, cfg.polar_pattern)),
                       key=_natural_key)
    if not files and cfg.polar_recursive:
        files = sorted(glob.glob(os.path.join(base, "**", "polar", cfg.polar_pattern),
                                 recursive=True), key=_natural_key)
    # 排除原始数据目录和输出目录，避免把 raw 或预处理副本当成 Polar
    files = [p for p in files
             if not _is_under(p, cfg.raw_dir)
             and not _is_under(p, cfg.out_dir)
             and not _is_under(p, cfg.preprocess_dir)]
    for path in files:
        entries.append(dict(path=path,
                            folder=os.path.splitext(os.path.basename(path))[0]))
    return entries


def collect_raw_files(cfg: QCConfig) -> List[Dict[str, Any]]:
    """收集原始戒指 CSV 及其起点时间（优先文件名，其次文件头）。"""
    files = sorted(glob.glob(os.path.join(cfg.raw_dir, cfg.raw_pattern)),
                   key=_natural_key)
    if cfg.folder is not None:
        try:
            idx = int(str(cfg.folder))
            files = [files[idx - 1]] if 1 <= idx <= len(files) else []
        except ValueError:
            wanted = str(cfg.folder).lower()
            files = [p for p in files if wanted in os.path.basename(p).lower()]
    if cfg.max_records:
        files = files[:int(cfg.max_records)]
    items: List[Dict[str, Any]] = []
    for path in files:
        t = raw_time_from_filename(path)
        if t is None:
            t = raw_time_from_file(path, cfg)
        items.append(dict(path=path, start_epoch=t))
    return items


def pair_raw_to_polar(raw_items: List[Dict[str, Any]],
                      polar_items: List[Dict[str, Any]],
                      cfg: QCConfig) -> Tuple[Dict[int, int], set, List[int]]:
    """
    以原始记录为中心，按起始时间做一对一配对。
    返回（Raw->Polar、已用 Polar 索引集合、未匹配 Polar 索引）。
    """
    candidates: List[Tuple[float, int, int]] = []
    for ri, r in enumerate(raw_items):
        r_t = r.get("start_epoch")
        if r_t is None or not np.isfinite(r_t):
            continue
        for pi, p in enumerate(polar_items):
            p_t = p.get("start_epoch")
            if p_t is None or not np.isfinite(p_t):
                continue
            diff = abs(float(r_t) - float(p_t))
            if diff <= cfg.max_pair_offset_s:
                candidates.append((diff, ri, pi))
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))

    assigned_r: Dict[int, int] = {}
    assigned_p: set = set()
    for diff, ri, pi in candidates:
        if ri not in assigned_r and pi not in assigned_p:
            assigned_r[ri] = pi
            assigned_p.add(pi)
    extra_polar = [pi for pi in range(len(polar_items)) if pi not in assigned_p]
    return assigned_r, assigned_p, extra_polar


# ---------------------------------------------------------------------------
# 窗口级信号 QC
# ---------------------------------------------------------------------------

def _bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 3) -> np.ndarray:
    # 执行零相位 Butterworth 带通滤波，并安全处理奈奎斯特频率边界。
    nyq = fs / 2.0
    hi = min(hi, nyq * 0.95)
    lo = max(lo, 0.01)
    if not (0 < lo < hi < nyq):
        return x - np.nanmean(x)
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x - np.nanmean(x))


def _spectrum(seg: np.ndarray, fs: float, nfft: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    # 计算 Hann 窗加权周期图，返回（频率，功率）。
    n = len(seg)
    if n < 8:
        return np.array([]), np.array([])
    w = np.hanning(n)
    nfft = max(nfft, int(2 ** np.ceil(np.log2(n))))
    F = np.fft.rfft((seg - np.mean(seg)) * w, nfft)
    P = np.abs(F) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    return f, P


def _local_peaks(f: np.ndarray, P: np.ndarray, rel_height: float = 0.10,
                 max_peaks: int = 8) -> List[int]:
    # 返回高于 rel_height × max(P) 的局部频谱峰索引。
    if len(P) < 3:
        return []
    thr = rel_height * np.nanmax(P)
    idx = [i for i in range(1, len(P) - 1)
           if P[i] > P[i - 1] and P[i] >= P[i + 1] and P[i] >= thr]
    idx.sort(key=lambda i: P[i], reverse=True)
    return idx[:max_peaks]


def window_metrics(raw: RawData, polar: Optional[PolarData],
                   cfg: QCConfig) -> pd.DataFrame:
    """
    使用长度为 win_sec、步长为 hop_sec 的窗口计算 QC 指标。

    指标分为三组：
      - 信号可用性：AC/DC、平线比例、加速度能量
      - 运动耦合：PPG-ACC 相干性、步态谐波匹配
      - HR 可观测性：相对于 Polar 的 HR 频带功率比和信噪比（仅用于 QC）
    """
    fs = float(raw.fs_measured)
    win = max(2.0, float(cfg.win_sec))
    hop = max(0.1, float(cfg.hop_sec))
    n = int(round(win * fs))
    step = int(round(hop * fs))
    if n < 16 or len(raw.green) < n:
        return pd.DataFrame()

    green = raw.green.astype(np.float64)
    acc = raw.acc.astype(np.float64)
    temp = raw.temp.astype(np.float64) if raw.temp is not None else None

    # 先对 NaN 做一次插值填补，避免滤波器无法处理
    if not np.isfinite(green).all():
        idx = np.arange(len(green))
        good = np.isfinite(green)
        green = np.interp(idx, idx[good], green[good]) if good.any() else np.zeros_like(green)
    for k in range(3):
        v = acc[:, k]
        if not np.isfinite(v).all():
            idx = np.arange(len(v))
            good = np.isfinite(v)
            acc[:, k] = np.interp(idx, idx[good], v[good]) if good.any() else np.zeros_like(v)

    lo, hi = cfg.band_lo_hz, cfg.band_hi_hz

    # 与 HR v1.2 完全同源的预处理：
    #   PPG 形态带 0.4–5 Hz，HR 带 0.55–3.5 Hz，ACC 0.25–10 Hz。
    # QC 指标仍用原来的 0.5–4 Hz ACC 带，避免改变既有标签阈值。
    ppg_morph, ppg_hr, acc_f = prepare_hrv12_signals(green, acc, fs)
    green_bp = ppg_hr
    acc_mag = np.linalg.norm(acc, axis=1)
    acc_bp = _bandpass(acc_mag, fs, lo, hi)
    acc_mag_f = np.linalg.norm(acc_f, axis=1)
    motion_threshold = float(getattr(cfg, "motion_threshold", 30.0))

    # 将 Polar 相对时间映射到 Unix 时间轴
    pol_t_epoch = None
    pol_hr = None
    if polar is not None and polar.start_epoch is not None:
        pol_t_epoch = polar.start_epoch + polar.t
        pol_hr = polar.hr
    raw_t0_epoch = raw.t0

    rows: List[Dict[str, Any]] = []
    for s in range(0, len(green) - n + 1, step):
        seg_raw = green[s:s + n]
        seg_bp = green_bp[s:s + n]
        seg_morph = ppg_morph[s:s + n]
        seg_acc = acc[s:s + n]
        seg_acc_bp = acc_bp[s:s + n]
        seg_acc_f = acc_f[s:s + n]

        t_start = raw_t0_epoch + s / fs
        t_center = t_start + (n / 2.0) / fs
        t_end = t_start + n / fs

        mean = float(np.mean(seg_raw))
        std = float(np.std(seg_raw))
        acdc = std / max(abs(mean), EPS)
        flat_frac = float(np.mean(np.abs(np.diff(seg_raw)) < 1.0))

        f, P = _spectrum(seg_bp, fs)
        band = (f >= lo) & (f <= hi)
        fb, Pb = f[band], P[band]
        if len(Pb) == 0 or not np.isfinite(Pb).any() or Pb.sum() <= 0:
            continue
        k = int(np.argmax(Pb))
        f_peak = float(fb[k])
        p_peak = float(Pb[k])
        p_med = float(np.median(Pb))
        peak_snr = p_peak / (p_med + EPS)

        # HR 频带的频谱熵（归一化到 0～1）
        pnorm = Pb / (Pb.sum() + EPS)
        entropy = float(-np.sum(pnorm * np.log(pnorm + 1e-12)) / np.log(len(pnorm)))

        # 原始 PPG 高频/脉冲型杂波：4–10 Hz 功率 / 0.5–4 Hz 功率。
        # 正常静息 PPG 的该比值通常 <0.15；脉冲/方波/高频加性干扰会明显升高。
        fr, Pr = _spectrum(seg_raw, fs)
        p_low = float(Pr[(fr >= 0.5) & (fr <= 4.0)].sum())
        p_high = float(Pr[(fr >= 4.0) & (fr <= 10.0)].sum())
        hf_noise_ratio = p_high / (p_low + EPS)

        # 尖峰计数：用 0.5 s 中值滤波后的残差，幅值超过脉冲 IQR 3 倍即算尖峰。
        # 这样既能捕捉 LLP/MJJ 的密集窄脉冲，也能捕捉 WXM 那种幅值很大、
        # 但频率不一定很高的孤立/成簇尖峰。
        k_med = max(3, int(round(0.5 * fs)) | 1)
        base = signal.medfilt(seg_raw, kernel_size=k_med)
        residual = seg_raw - base
        pulse_amp = float(np.percentile(seg_bp, 75) - np.percentile(seg_bp, 25))
        if pulse_amp > EPS:
            spike_idx, _ = signal.find_peaks(
                np.abs(residual), height=3.0 * pulse_amp,
                distance=max(1, int(round(0.05 * fs))),
            )
            spike_count = int(len(spike_idx))
        else:
            spike_count = 0

        # 加速度频带指标
        acc_std_bp_mg = float(np.std(seg_acc_bp))
        acc_std_raw_mg = float(np.std(seg_acc))
        # 只在低运动窗口判“脉冲/杂波”，避免把真实运动高频误判。
        low_motion = acc_std_bp_mg <= cfg.impulse_motion_max_mg
        flag_impulse = bool(
            low_motion
            and (hf_noise_ratio >= cfg.hf_noise_ratio_warn
                 or spike_count >= cfg.impulse_spike_count_warn)
        )
        fa, Pa = _spectrum(seg_acc_bp, fs)
        band_a = (fa >= lo) & (fa <= hi)
        fab, Pab = fa[band_a], Pa[band_a]
        acc_peak_hz = float(fab[int(np.argmax(Pab))]) if len(Pab) else np.nan
        acc_peaks = [float(fab[i]) for i in _local_peaks(fab, Pab, rel_height=0.20)] if len(Pab) else []

        # 温度稳定性指标（温度列可选）
        temp_mean = temp_std = temp_min = temp_max = temp_missing = temp_slope = np.nan
        if temp is not None:
            seg_temp = temp[s:s + n]
            good_t = np.isfinite(seg_temp)
            temp_missing = float(1.0 - good_t.mean())
            if good_t.any():
                tv = seg_temp[good_t]
                temp_mean = float(np.mean(tv))
                temp_std = float(np.std(tv))
                temp_min = float(np.min(tv))
                temp_max = float(np.max(tv))
                if good_t.sum() >= 3:
                    tx = np.arange(n, dtype=float)[good_t]
                    temp_slope = float(np.polyfit(tx, tv, 1)[0] * fs)  # 摄氏度/秒

        # PPG 与 ACC 的相干性
        try:
            nperseg = int(min(256, n))
            noverlap = int(min(nperseg // 2, nperseg - 1))
            fc, C = signal.coherence(seg_bp, seg_acc_bp, fs=fs,
                                     nperseg=nperseg, noverlap=noverlap)
            band_c = (fc >= lo) & (fc <= hi)
            coh_max = float(np.nanmax(C[band_c])) if band_c.any() else np.nan
            if acc_peaks and band_c.any():
                j = int(np.argmin(np.abs(fc - acc_peak_hz)))
                coh_at_acc = float(C[j])
            else:
                coh_at_acc = np.nan
        except Exception:
            coh_max, coh_at_acc = np.nan, np.nan

        # 步态匹配：PPG 主峰是否接近 ACC 主峰或其谐波
        gait_match = False
        gait_dist = np.nan
        gait_overlap = 0.0
        if acc_peaks:
            best = np.inf
            for fa0 in acc_peaks:
                for cand in (fa0 / 2.0, fa0, 2.0 * fa0, 3.0 * fa0):
                    if lo <= cand <= hi:
                        d = abs(f_peak - cand)
                        best = min(best, d)
            gait_dist = float(best) if np.isfinite(best) else np.nan
            gait_match = bool(np.isfinite(gait_dist) and gait_dist <= 0.05)
            ov = 0.0
            for fa0 in acc_peaks:
                for cand in (fa0 / 2.0, fa0, 2.0 * fa0, 3.0 * fa0):
                    if lo <= cand <= hi:
                        m = np.abs(fb - cand) <= 0.05
                        if m.any():
                            ov += float(Pb[m].max())
            gait_overlap = float(ov / (Pb.sum() + EPS))

        # 相对于 Polar 判断 HR 是否可观测（仅作为 QC 标签，不作为模型输入）
        polar_hr = np.nan
        hr_ratio = np.nan
        hr_snr = np.nan
        dom_err = np.nan
        oracle_peak_bpm = np.nan
        oracle_err = np.nan
        polar_cov = 0
        if pol_t_epoch is not None and pol_hr is not None:
            if pol_t_epoch[0] <= t_center <= pol_t_epoch[-1]:
                polar_cov = 1
                polar_hr = float(np.interp(t_center, pol_t_epoch, pol_hr))
                f_hr = polar_hr / 60.0
                m = np.abs(fb - f_hr) <= 0.05
                if m.any():
                    p_hr = float(Pb[m].max())
                else:
                    p_hr = float(np.interp(f_hr, fb, Pb))
                hr_ratio = p_hr / (p_peak + EPS)
                hr_snr = p_hr / (p_med + EPS)
                dom_err = abs(f_peak * 60.0 - polar_hr)
                loc = _local_peaks(fb, Pb, rel_height=0.02, max_peaks=12)
                if loc:
                    j = min(loc, key=lambda i: abs(fb[i] * 60.0 - polar_hr))
                    oracle_peak_bpm = float(fb[j] * 60.0)
                    oracle_err = abs(oracle_peak_bpm - polar_hr)

        # 基本可用性标志
        flag_dc = acdc < cfg.acdc_min
        flag_flat = flat_frac > cfg.flat_frac_max
        flag_acc_low = acc_std_bp_mg < cfg.acc_std_min_mg
        flag_acc_high = acc_std_bp_mg > cfg.acc_std_max_mg
        flag_coh = (np.isfinite(coh_max) and coh_max >= cfg.coh_max_warn) or \
                   (np.isfinite(coh_at_acc) and coh_at_acc >= cfg.cohat_warn)
        flag_gait = gait_match and gait_overlap > 0.08
        flag_hr_weak = np.isfinite(hr_ratio) and (hr_ratio < cfg.hr_ratio_warn or
                                                  (np.isfinite(hr_snr) and hr_snr < cfg.hr_snr_warn))
        flag_spec_flat = np.isfinite(entropy) and entropy >= cfg.spec_entropy_warn

        # usable 只描述“该窗口能否用于 HR 分析”。污染（PPG-ACC 相干/步态匹配）
        # 是独立标签，不自动等于不可用；HR 频带偏弱只作为文件级告警
        # （hr_weak_frac_warn），不直接把窗口判死，否则步态污染会间接吞掉
        # 所有可训练窗口。频谱过平则说明没有可观测的周期成分，计入不可用。
        usable = not (flag_dc or flag_flat or flag_acc_low or flag_spec_flat)
        bad_window = (not usable) or flag_acc_high
        contaminated = bool(flag_coh or flag_gait)
        hr_observable = bool(np.isfinite(hr_ratio) and hr_ratio >= cfg.hr_ratio_warn
                             and (not np.isfinite(hr_snr) or hr_snr >= cfg.hr_snr_warn))

        # 与 HR v1.2 同源的特征。窗口级 CSV 直接输出，命名完全一致，
        # 便于把 QC 结果和 HR 模型特征逐窗口对照。
        hrv12_vec = extract_hrv12_features(
            seg_morph, seg_bp, seg_acc_f, fs=fs,
            motion_threshold=motion_threshold,
        )
        hrv12_feat = {
            name: float(value)
            for name, value in zip(HRV12_FEATURE_NAMES, hrv12_vec)
        }

        rows.append(dict(
            win_idx=len(rows),
            t_start_s=float(t_start - raw_t0_epoch),
            t_end_s=float(t_end - raw_t0_epoch),
            t_center_epoch=float(t_center),
            t_center_iso=iso(t_center),
            green_mean=mean,
            green_std=std,
            acdc=acdc,
            flat_frac=flat_frac,
            ppg_peak_hz=f_peak,
            ppg_peak_bpm=float(f_peak * 60.0),
            ppg_peak_snr=peak_snr,
            spectral_entropy=entropy,
            acc_std_mg=acc_std_bp_mg,
            acc_std_raw_mg=acc_std_raw_mg,
            qc_acc_peak_hz=acc_peak_hz,
            temp_mean=temp_mean,
            temp_std=temp_std,
            temp_min=temp_min,
            temp_max=temp_max,
            temp_missing_frac=temp_missing,
            temp_slope_c_per_s=temp_slope,
            coh_max=coh_max,
            coh_at_acc=coh_at_acc,
            gait_match=int(gait_match),
            gait_dist_hz=gait_dist,
            gait_overlap=gait_overlap,
            polar_hr=polar_hr,
            polar_in_window=polar_cov,
            hr_ratio=hr_ratio,
            hr_snr=hr_snr,
            dom_err_bpm=dom_err,
            oracle_peak_bpm=oracle_peak_bpm,
            oracle_err_bpm=oracle_err,
            flag_dc=int(flag_dc),
            flag_flat=int(flag_flat),
            flag_acc_low=int(flag_acc_low),
            flag_acc_high=int(flag_acc_high),
            flag_coh=int(flag_coh),
            flag_gait=int(flag_gait),
            flag_hr_weak=int(flag_hr_weak),
            flag_spec_flat=int(flag_spec_flat),
            flag_impulse=int(flag_impulse),
            hf_noise_ratio=float(hf_noise_ratio),
            spike_count=int(spike_count),
            usable=int(usable),
            bad_window=int(bad_window),
            contaminated=int(contaminated),
            hr_observable=int(hr_observable),
            **hrv12_feat,
        ))

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # 坏窗口 = 不可用（含 HR 太弱/频谱过平），或运动强度超过上限。
    # 单纯“污染”不会自动成为坏窗口。
    df["bad_window"] = ((df["usable"] == 0) | (df["flag_acc_high"] == 1)).astype(int)
    return df


# ---------------------------------------------------------------------------
# 文件级 QC 与指标汇总
# ---------------------------------------------------------------------------

def _issue(level: str, code: str, msg: str) -> Dict[str, str]:
    return dict(level=level, code=code, msg=msg)


def _grade(score: float, cfg: QCConfig) -> str:
    if score >= cfg.grade_excellent:
        return "优秀"
    if score >= cfg.grade_good:
        return "良好"
    if score >= cfg.grade_attention:
        return "需关注"
    return "不可用"


def check_record(rec: Record, cfg: QCConfig) -> None:
    # 执行文件级检查，并将窗口指标汇总到 rec.summary。
    issues: List[Dict[str, Any]] = list(rec.issues)
    raw, polar = rec.raw, rec.polar

    def has_code(code: str) -> bool:
        return any(i.get("code") == code for i in issues)

    if raw is None and not has_code("RAW_PARSE"):
        issues.append(_issue("FAIL", "RAW_MISSING", "该记录没有可用的原始 CSV"))
    if raw is not None:
        issues.extend(raw.issues)
    if polar is not None:
        issues.extend(polar.issues)

    if polar is None:
        if not rec.polar_path:
            issues.append(_issue("INFO", "POLAR_MISSING", "缺少 Polar 金标，已跳过金标准检查"))
        elif not has_code("POLAR_PARSE"):
            issues.append(_issue("INFO", "POLAR_UNREADABLE",
                                 "Polar 文件不可用，已跳过金标准检查"))
        if cfg.polar_required:
            issues.append(_issue("FAIL", "POLAR_REQUIRED",
                                 "配置要求 Polar 金标准，但没有可用的 Polar 文件"))

    s: Dict[str, Any] = dict(folder=rec.folder)
    s["raw_file"] = os.path.basename(raw.path) if raw else ""
    s["polar_file"] = os.path.basename(polar.path) if polar else ""
    s["polar_used"] = int(polar is not None)
    s["pair_offset_s"] = finite(rec.pair_offset_s)

    # 原始记录：时长、采样率、时间戳格式、丢包
    if raw is not None:
        s.update(dict(
            raw_rows=raw.n_rows,
            raw_packets=raw.n_packets,
            raw_duration_s=finite(raw.duration_s),
            fs_measured=finite(raw.fs_measured),
            fs_claimed=finite(cfg.nominal_fs),
            fs_ratio=finite(raw.fs_measured / cfg.nominal_fs) if cfg.nominal_fs else None,
            raw_start=raw.stats.get("t0_iso", ""),
            raw_end=raw.stats.get("t1_iso", ""),
            raw_green_std=raw.stats.get("green_std"),
            raw_green_unique=raw.stats.get("green_unique"),
            raw_time_format=raw.stats.get("time_format_input", ""),
            raw_format=raw.stats.get("raw_format", "csv"),
            source_file=raw.stats.get("source_file", os.path.basename(str(raw.path))),
            time_normalized=int(raw.time_normalized),
            preprocessed_raw_path=raw.stats.get("preprocessed_raw_path", ""),
            ppg_nan_frac=raw.stats.get("ppg_nan_frac"),
            acc_nan_frac=raw.stats.get("acc_nan_frac"),
            saturation_frac=raw.stats.get("saturation_frac"),
            freeze_frac=raw.stats.get("freeze_frac"),
            freeze_max_s=raw.stats.get("freeze_max_s"),
            missing_packets=int(raw.stats.get("missing_packets", 0)),
            missing_packet_frac=finite(raw.stats.get("missing_packet_frac", 0.0)),
            missing_samples=int(raw.stats.get("missing_samples", 0)),
            time_loss_s=finite(raw.stats.get("time_loss_s", 0.0)),
            time_loss_frac=finite(raw.stats.get("time_loss_frac", 0.0)),
            time_gap_count=int(raw.stats.get("time_gap_count", 0)),
            time_short_gap_count=int(raw.stats.get("time_short_gap_count", 0)),
            time_gap_max_s=finite(raw.stats.get("time_gap_max_s", 0.0)),
            timestamp_span_s=finite(raw.stats.get("timestamp_span_s", raw.duration_s)),
            temp_col=raw.stats.get("temp_col", ""),
            temp_nonnull=raw.stats.get("temp_nonnull"),
            temp_min=raw.stats.get("temp_min"),
            temp_max=raw.stats.get("temp_max"),
            temp_mean=raw.stats.get("temp_mean"),
            temp_std=raw.stats.get("temp_std"),
        ))
        s["raw_columns"] = ";".join(raw.stats.get("raw_columns", []))
        file_duration = getattr(rec, "original_duration_s", None)
        try:
            file_duration = float(file_duration)
        except (TypeError, ValueError):
            file_duration = None
        if file_duration is None or file_duration <= 0:
            file_duration = float(raw.duration_s)
        if file_duration < cfg.min_duration_s:
            issues.append(_issue("FAIL", "RAW_TOO_SHORT",
                                 f"戒指原始记录时长 {file_duration:.1f}s 小于 "
                                 f"{cfg.min_duration_s:g}s"))
        tlf = finite(raw.stats.get("time_loss_frac", 0.0)) or 0.0
        if tlf > cfg.max_missing_packet_frac:
            issues.append(_issue(
                "WARN", "TIME_LOSS",
                f"时间戳/样本序号不连续：估计缺失 {int(raw.stats.get('missing_samples', 0))} 样本"
                f"（{float(raw.stats.get('time_loss_s', 0.0)):.1f}s，{tlf*100:.2f}%），"
                f"{int(raw.stats.get('time_gap_count', 0))} 个缺口"))

    if polar is not None:
        s.update(dict(
            polar_samples=polar.stats.get("n_samples"),
            polar_duration_s=finite(polar.duration_s),
            polar_start=polar.stats.get("start_time", ""),
            polar_name_meta_diff_s=polar.stats.get("name_meta_diff_s"),
            polar_hr_min=polar.stats.get("hr_min"),
            polar_hr_max=polar.stats.get("hr_max"),
            polar_hr_mean=polar.stats.get("hr_mean"),
            polar_hr_nan=polar.stats.get("hr_nan"),
            polar_hr_zero=polar.stats.get("hr_zero"),
            preprocessed_polar_path=polar.stats.get("preprocessed_polar_path", ""),
        ))

    # 时间对齐：raw.t0 使用归一化后的完整 epoch 毫秒；Polar 起点来自元数据/文件名。
    offset = None
    coverage = None
    if raw is not None and polar is not None and polar.start_epoch is not None:
        offset = raw.t0 - polar.start_epoch
        pol_t0 = polar.start_epoch + float(np.nanmin(polar.t))
        pol_t1 = polar.start_epoch + float(np.nanmax(polar.t))
        ov0 = max(raw.t0, pol_t0)
        ov1 = min(raw.t1, pol_t1)
        coverage = max(0.0, (ov1 - ov0)) / max(1e-9, raw.duration_s)
        s["raw_minus_polar_s"] = finite(offset)
        s["polar_coverage_frac"] = finite(coverage)
        s["polar_t0_epoch"] = finite(pol_t0)
        s["polar_t1_epoch"] = finite(pol_t1)
        if abs(offset) > cfg.max_abs_offset_s:
            issues.append(_issue("FAIL", "ALIGN_OFFSET",
                                 f"原始数据起点相对 Polar 起点偏移 {offset:+.1f} 秒，"
                                 f"超过上限 {cfg.max_abs_offset_s:g} 秒"))
        elif abs(offset) > 10.0:
            issues.append(_issue("WARN", "ALIGN_OFFSET",
                                 f"原始数据起点相对 Polar 起点偏移 {offset:+.1f} 秒"
                                 f"（请检查时钟同步；分析时会逐文件对齐）"))
        if coverage < cfg.min_polar_cov:
            issues.append(_issue("FAIL", "POLAR_COVERAGE",
                                 f"原始记录与 Polar 的重叠覆盖率只有 {coverage*100:.0f}%，"
                                 f"低于 {cfg.min_polar_cov*100:.0f}%"))
        elif coverage < 0.80:
            issues.append(_issue("WARN", "POLAR_COVERAGE",
                                 f"原始记录与 Polar 的重叠覆盖率为 {coverage*100:.0f}%"))

    # 汇总窗口级指标
    w = rec.windows
    if w is not None and not w.empty:
        n = len(w)
        s.update(dict(
            n_windows=int(n),
            win_sec=float(cfg.win_sec),
            hop_sec=float(cfg.hop_sec),
            usable_frac=finite(w["usable"].mean()),
            bad_window_frac=finite(w["bad_window"].mean()),
            contaminated_frac=finite(w["contaminated"].mean()),
            gait_match_frac=finite(w["gait_match"].mean()),
            hr_observable_frac=finite(w["hr_observable"].mean()),
            hr_weak_frac=finite(w["flag_hr_weak"].mean()),
            spec_flat_frac=finite(w["flag_spec_flat"].mean()),
            flag_dc_frac=finite(w["flag_dc"].mean()),
            flag_flat_frac=finite(w["flag_flat"].mean()),
            flag_acc_low_frac=finite(w["flag_acc_low"].mean()),
            flag_acc_high_frac=finite(w["flag_acc_high"].mean()),
            flag_coh_frac=finite(w["flag_coh"].mean()),
            flag_gait_frac=finite(w["flag_gait"].mean()),
            acdc_median=finite(w["acdc"].median()),
            flat_frac_median=finite(w["flat_frac"].median()),
            ppg_peak_snr_median=finite(w["ppg_peak_snr"].median()),
            spectral_entropy_median=finite(w["spectral_entropy"].median()),
            spectral_entropy_p90=finite(w["spectral_entropy"].quantile(0.90)),
            acc_std_mg_median=finite(w["acc_std_mg"].median()),
            coh_max_median=finite(w["coh_max"].median()),
            coh_at_acc_median=finite(w["coh_at_acc"].median()),
            gait_overlap_median=finite(w["gait_overlap"].median()),
            hr_ratio_median=finite(w["hr_ratio"].median()),
            hr_ratio_p25=finite(w["hr_ratio"].quantile(0.25)),
            hr_snr_median=finite(w["hr_snr"].median()),
            dom_within5_pct=finite((w["dom_err_bpm"] <= 5).mean() * 100.0),
            dom_within10_pct=finite((w["dom_err_bpm"] <= 10).mean() * 100.0),
            oracle_within5_pct=finite((w["oracle_err_bpm"] <= 5).mean() * 100.0),
            oracle_within10_pct=finite((w["oracle_err_bpm"] <= 10).mean() * 100.0),
            oracle_err_median=finite(w["oracle_err_bpm"].median()),
            ppg_peak_bpm_median=finite(w["ppg_peak_bpm"].median()),
            acc_peak_hz_median=finite(w["qc_acc_peak_hz"].median()),
            temp_mean_median=finite(w["temp_mean"].median()),
            temp_std_median=finite(w["temp_std"].median()),
            temp_missing_frac=finite(w["temp_missing_frac"].mean()),
            temp_slope_median=finite(w["temp_slope_c_per_s"].median()),
            # 与 HR v1.2 同源的特征中位数，便于在 qc_summary 中快速筛查。
            psd_hr_bpm_median=finite(w["psd_hr_bpm"].median()),
            acf_hr_bpm_median=finite(w["acf_hr_bpm"].median()),
            psd_snr_db_median=finite(w["psd_snr_db"].median()),
            acc_rms_median=finite(w["acc_rms"].median()),
            anc_psd_hr_bpm_median=finite(w["anc_psd_hr_bpm"].median()),
            anc_energy_ratio_median=finite(w["anc_energy_ratio"].median()),
            ppg_acc_coherence_median=finite(w["ppg_acc_coherence"].median()),
            motion_flag_frac=finite(w["motion_flag"].mean()),
            hf_noise_ratio_median=finite(w["hf_noise_ratio"].median()),
            hf_noise_ratio_p90=finite(w["hf_noise_ratio"].quantile(0.90)),
            spike_count_median=finite(w["spike_count"].median()),
            impulse_frac=finite(w["flag_impulse"].mean()),
            impulse_window_count=int(w["flag_impulse"].sum()),
        ))
        if s["bad_window_frac"] is not None and s["bad_window_frac"] > cfg.bad_window_frac_fail:
            issues.append(_issue("FAIL", "BAD_WINDOWS",
                                 f"坏窗口比例 {s['bad_window_frac']*100:.0f}%，"
                                 f"超过 {cfg.bad_window_frac_fail*100:.0f}%"))
        elif s["bad_window_frac"] is not None and s["bad_window_frac"] > cfg.bad_window_frac_warn:
            issues.append(_issue("WARN", "BAD_WINDOWS",
                                 f"坏窗口比例 {s['bad_window_frac']*100:.0f}%，"
                                 f"超过 {cfg.bad_window_frac_warn*100:.0f}%"))
        if s["spec_flat_frac"] is not None and s["spec_flat_frac"] > cfg.spec_flat_frac_warn:
            issues.append(_issue(
                "WARN", "SPECTRAL_ENTROPY",
                f"{s['spec_flat_frac']*100:.0f}% 的窗口频谱熵 ≥ "
                f"{cfg.spec_entropy_warn:g}（频谱过平，HR 峰较弱）"))
        if s["hr_weak_frac"] is not None and s["hr_weak_frac"] > cfg.hr_weak_frac_warn:
            issues.append(_issue(
                "WARN", "HR_WEAK_FRAC",
                f"{s['hr_weak_frac']*100:.0f}% 的窗口 HR 频带功率偏弱，"
                f"超过 {cfg.hr_weak_frac_warn*100:.0f}%"))
        if s["gait_match_frac"] is not None and s["gait_match_frac"] > cfg.gait_frac_warn:
            issues.append(_issue("WARN", "GAIT_CONTAMINATION",
                                 f"PPG 主峰在 {s['gait_match_frac']*100:.0f}% 的窗口中"
                                 f"与步态谐波匹配，超过 {cfg.gait_frac_warn*100:.0f}%"))
        if s["hr_ratio_median"] is not None and s["hr_ratio_median"] < cfg.hr_ratio_warn:
            issues.append(_issue("WARN", "HR_WEAK",
                                 f"HR 频带/主峰功率比中位数为 {s['hr_ratio_median']:.2f}，"
                                 f"低于 {cfg.hr_ratio_warn:g}；主峰通常不是 HR"))
        if s["coh_max_median"] is not None and s["coh_max_median"] >= cfg.coh_max_warn:
            issues.append(_issue("INFO", "HIGH_PPG_ACC_COHERENCE",
                                 f"PPG-ACC 最大相干性中位数为 {s['coh_max_median']:.2f}"))
    else:
        issues.append(_issue("FAIL", "NO_WINDOWS", "无法计算出任何 QC 窗口"))

    # 没有 Polar 时，所有依赖金标准的指标都留空，避免把“无参考”误读成 0% 达标
    if polar is None:
        for key in ("polar_coverage_frac", "raw_minus_polar_s", "polar_t0_epoch",
                    "polar_t1_epoch", "dom_within5_pct", "dom_within10_pct",
                    "oracle_within5_pct", "oracle_within10_pct", "oracle_err_median",
                    "hr_ratio_median", "hr_ratio_p25", "hr_snr_median",
                    "hr_observable_frac", "hr_weak_frac"):
            s[key] = None

    # ---- 三维质量评分：数据完整性 / PPG / ACC ----
    s["raw_missing"] = int(raw is None)
    s["polar_missing"] = int(polar is None and not rec.polar_path)

    if raw is None:
        completeness_pct = 0.0
    else:
        ppg_nan = finite(raw.stats.get("ppg_nan_frac")) or 0.0
        acc_nan = finite(raw.stats.get("acc_nan_frac")) or 0.0
        pkt_loss = finite(raw.stats.get("missing_packet_frac")) or 0.0
        completeness_pct = 100.0 * (1.0 - ppg_nan) * (1.0 - acc_nan) * (1.0 - pkt_loss)
    completeness_pct = float(np.clip(completeness_pct, 0.0, 100.0))

    ppg_ok_frac = 0.0
    if w is not None and not w.empty:
        ppg_ok = ((w["flag_dc"] == 0) & (w["flag_flat"] == 0)
                  & (w["flag_spec_flat"] == 0))
        ppg_ok_frac = float(ppg_ok.mean())
    sat_frac = finite(raw.stats.get("saturation_frac")) if raw is not None else 0.0
    sat_frac = sat_frac or 0.0
    ppg_score = 100.0 * ppg_ok_frac - min(30.0, 100.0 * sat_frac)
    ppg_score = float(np.clip(ppg_score, 0.0, 100.0))

    if raw is None:
        acc_score = 0.0
    else:
        freeze_frac = finite(raw.stats.get("freeze_frac")) or 0.0
        acc_nan = finite(raw.stats.get("acc_nan_frac")) or 0.0
        acc_score = 100.0 * (1.0 - freeze_frac) - 100.0 * acc_nan
        acc_med = finite(raw.stats.get("acc_std_bp_median_mg"))
        if acc_med is None:
            acc_med = s.get("acc_std_mg_median")
        if acc_med is not None and acc_med < cfg.acc_std_min_mg:
            acc_score -= 20.0
        if acc_med is not None and acc_med > cfg.acc_std_max_mg:
            acc_score -= 30.0
    acc_score = float(np.clip(acc_score, 0.0, 100.0))

    overall_score = (0.35 * completeness_pct + 0.40 * ppg_score + 0.25 * acc_score)
    overall_score = float(np.clip(overall_score, 0.0, 100.0))

    unusable_reasons: List[str] = []
    warnings: List[str] = []
    if raw is None:
        unusable_reasons.append("缺少戒指原始数据")
    else:
        if raw.duration_s < cfg.min_duration_s:
            unusable_reasons.append(f"记录时长不足（{raw.duration_s:.1f}s < {cfg.min_duration_s:g}s）")
        if completeness_pct < cfg.completeness_unusable_pct:
            unusable_reasons.append(f"数据完整度不足（{completeness_pct:.1f}%）")
        if ppg_score < cfg.ppg_usable_score:
            reasons = []
            if s.get("flat_frac_median") is not None and s["flat_frac_median"] > cfg.flat_frac_max:
                reasons.append("平坦线比例过高")
            if sat_frac > 0.01:
                reasons.append("PPG 饱和")
            if s.get("spectral_entropy_median") is not None and s["spectral_entropy_median"] >= cfg.spec_entropy_warn:
                reasons.append("频谱过平")
            if s.get("acdc_median") is not None and s["acdc_median"] < cfg.acdc_min:
                reasons.append("交流分量过低")
            unusable_reasons.append("PPG 质量不足" + (f"（{'、'.join(reasons)}）" if reasons else ""))
        if acc_score < cfg.acc_usable_score:
            reasons = []
            freeze_max = finite(raw.stats.get("freeze_max_s")) or 0.0
            if freeze_max >= cfg.freeze_fail_s:
                reasons.append(f"ACC 冻结 {freeze_max:.1f}s")
            if (finite(raw.stats.get("acc_nan_frac")) or 0) > 0.01:
                reasons.append("ACC 缺失")
            if s.get("acc_std_mg_median") is not None and s["acc_std_mg_median"] < cfg.acc_std_min_mg:
                reasons.append("ACC 能量过低")
            if s.get("acc_std_mg_median") is not None and s["acc_std_mg_median"] > cfg.acc_std_max_mg:
                reasons.append("ACC 能量过高")
            unusable_reasons.append("ACC 质量不足" + (f"（{'、'.join(reasons)}）" if reasons else ""))
        if (finite(raw.stats.get("freeze_max_s")) or 0.0) >= cfg.freeze_fail_s:
            unusable_reasons.append("ACC 长时间冻结，设备可能卡死")
        freeze_max_val = finite(raw.stats.get("freeze_max_s")) or 0.0
        if cfg.freeze_warn_s <= freeze_max_val < cfg.freeze_fail_s:
            warnings.append(f"ACC 冻结 {freeze_max_val:.1f}s，接近设备卡死风险")
        if raw.fs_measured and cfg.nominal_fs > 0:
            if abs(raw.fs_measured / cfg.nominal_fs - 1.0) > cfg.fs_tolerance_frac:
                warnings.append(f"实测采样率 {raw.fs_measured:.2f} Hz 与标称 {cfg.nominal_fs:g} Hz 不一致")
        if (finite(raw.stats.get("missing_packet_frac")) or 0.0) > cfg.max_missing_packet_frac:
            warnings.append("丢包比例超过阈值")
        if w is None or w.empty:
            unusable_reasons.append("无法计算窗口指标")

    if polar is None:
        if not rec.polar_path:
            warnings.append("缺少 Polar 金标，未计算 HR 误差")
        else:
            warnings.append("Polar 文件解析失败，未计算 HR 误差")
    else:
        if s.get("gait_match_frac") is not None and s["gait_match_frac"] > cfg.gait_frac_warn:
            warnings.append("步态污染窗口比例偏高")
        if s.get("hr_weak_frac") is not None and s["hr_weak_frac"] > cfg.hr_weak_frac_warn:
            warnings.append("HR 频带偏弱窗口比例偏高")
        if s.get("raw_minus_polar_s") is not None and abs(s["raw_minus_polar_s"]) > 10.0:
            warnings.append("原始数据与 Polar 时钟偏移超过 10 s")

    grade = "不可用" if unusable_reasons else _grade(overall_score, cfg)
    if unusable_reasons:
        conclusion = "不可用"
    elif grade in ("优秀", "良好"):
        conclusion = "可用"
    else:
        conclusion = "需关注"

    s.update(dict(
        completeness_pct=finite(completeness_pct),
        ppg_score=finite(ppg_score),
        acc_score=finite(acc_score),
        overall_score=finite(overall_score),
        grade=grade,
        conclusion=conclusion,
        usable=int(conclusion != "不可用"),
        reasons="；".join(dict.fromkeys(unusable_reasons)),
        warnings="；".join(dict.fromkeys(warnings)),
    ))

    # 判定文件状态
    levels = [i["level"] for i in issues]
    if "FAIL" in levels:
        status = "FAIL"
    elif "WARN" in levels:
        status = "WARN"
    else:
        status = "PASS"

    # 根据 HR 可观测性划分可用性等级；该等级独立于文件状态。
    # 没有 Polar 时无法评估 HR 可观测性，分级记为 N/A。
    tier = "C"
    usable_frac = s.get("usable_frac") or 0.0
    bad_frac = s.get("bad_window_frac") or 0.0
    if polar is None:
        tier = "N/A"
    elif usable_frac >= 0.90 and bad_frac <= cfg.bad_window_frac_warn:
        ratio = s.get("hr_ratio_median") or 0.0
        snr = s.get("hr_snr_median") or 0.0
        oracle5 = s.get("oracle_within5_pct") or 0.0
        if ratio >= 0.50 and snr >= 5.0:
            tier = "A"
        elif ratio >= 0.12 or oracle5 >= 35.0:
            tier = "B"

    rec.issues = issues
    rec.status = status
    rec.tier = tier
    s["status"] = status
    s["tier"] = tier
    s["file_usable"] = int(conclusion != "不可用")
    s["n_issues"] = len(issues)
    s["n_fail"] = int(sum(1 for i in issues if i["level"] == "FAIL"))
    s["n_warn"] = int(sum(1 for i in issues if i["level"] == "WARN"))
    s["issues"] = " | ".join(f"[{i['level']}:{i['code']}] {i['msg']}" for i in issues)
    rec.summary = s


def discover_records(cfg: QCConfig) -> Tuple[List[Record], List[str]]:
    """
    新输入结构：根目录下每个子文件夹是一组数据，组内有 raw_subdir（戒指）
    和 polar_subdir（polar）。Polar 为空时只做原始信号 QC，并在报告中标注。
    """
    root = cfg.root
    if not root or not os.path.isdir(root):
        return [], []
    folders = []
    for name in os.listdir(root):
        path = os.path.join(root, name)
        if not os.path.isdir(path) or name.startswith("."):
            continue
        if _is_under(path, cfg.out_dir) or _is_under(path, cfg.preprocess_dir):
            continue
        # 只把包含戒指或 polar 子目录的文件夹当作数据组
        if not (os.path.isdir(os.path.join(path, cfg.raw_subdir))
                or os.path.isdir(os.path.join(path, cfg.polar_subdir))):
            continue
        folders.append(name)
    folders.sort(key=_natural_key)
    if cfg.folder is not None:
        try:
            idx = int(str(cfg.folder))
            folders = [folders[idx - 1]] if 1 <= idx <= len(folders) else []
        except ValueError:
            folders = [f for f in folders if str(cfg.folder) in f]
    if cfg.max_records:
        folders = folders[:int(cfg.max_records)]

    records: List[Record] = []
    missing_polar: List[str] = []
    any_polar = False
    for name in folders:
        t_start = time.perf_counter()
        rec = Record(folder=name)
        fdir = os.path.join(root, name)
        rdir = os.path.join(fdir, cfg.raw_subdir) if cfg.raw_subdir else fdir
        pdir = os.path.join(fdir, cfg.polar_subdir) if cfg.polar_subdir else fdir
        raw_files = sorted(glob.glob(os.path.join(rdir, cfg.raw_pattern)), key=_natural_key)
        polar_files = sorted(glob.glob(os.path.join(pdir, cfg.polar_pattern)), key=_natural_key)

        if raw_files:
            rec.raw_path = raw_files[0]
            if len(raw_files) > 1:
                rec.issues.append(_issue("INFO", "RAW_MULTIPLE",
                                         f"该组有 {len(raw_files)} 个原始 CSV，只使用第一个："
                                         f"{os.path.basename(raw_files[0])}"))
        else:
            rec.issues.append(_issue("FAIL", "RAW_MISSING", "缺少戒指原始数据"))

        if polar_files:
            any_polar = True
            rec.polar_path = polar_files[0]
            if len(polar_files) > 1:
                rec.issues.append(_issue("INFO", "POLAR_MULTIPLE",
                                         f"该组有 {len(polar_files)} 个 Polar CSV，只使用第一个："
                                         f"{os.path.basename(polar_files[0])}"))
        else:
            missing_polar.append(name)

        if rec.raw_path:
            try:
                rec.firmware_checks = firmware_precheck(rec.raw_path, cfg)
            except Exception as exc:
                rec.issues.append(_issue("INFO", "FIRMWARE_CHECK_UNAVAILABLE", str(exc)))
            try:
                rec.raw = load_raw(rec.raw_path, cfg)
            except Exception as exc:
                rec.issues.append(_issue("FAIL", "RAW_PARSE", f"原始 CSV 解析失败：{exc}"))
        if rec.polar_path:
            try:
                rec.polar = load_polar(rec.polar_path, cfg)
                if cfg.write_preprocessed_data:
                    p = write_preprocessed_polar(rec.polar, rec.polar_path, cfg, rec.polar.issues)
                    rec.polar.stats["preprocessed_polar_path"] = p
            except Exception as exc:
                rec.issues.append(_issue("WARN", "POLAR_PARSE", f"Polar CSV 解析失败：{exc}"))

        if rec.raw is not None and rec.polar is not None and rec.polar.start_epoch is not None:
            t_raw = raw_time_from_filename(rec.raw_path)
            if t_raw is not None:
                rec.pair_offset_s = float(t_raw) - float(rec.polar.start_epoch)

        if rec.raw is not None:
            try:
                rec.windows = window_metrics(rec.raw, rec.polar, cfg)
            except Exception as exc:
                rec.issues.append(_issue("FAIL", "WINDOW_METRICS",
                                         f"窗口 QC 计算失败：{exc}"))
                rec.windows = pd.DataFrame()

        try:
            check_record(rec, cfg)
        except Exception as exc:
            rec.issues.append(_issue("FAIL", "CHECK_RECORD",
                                     f"文件级 QC 计算失败：{exc}"))
            rec.status = "FAIL"
            rec.tier = "C"
            rec.summary = dict(folder=name, status="FAIL", tier="C",
                               n_fail=1, n_warn=0, n_issues=1,
                               issues=f"[FAIL:CHECK_RECORD] {exc}")
        rec.summary["elapsed_s"] = float(time.perf_counter() - t_start)
        records.append(rec)

    cfg.polar_available = any_polar
    return records, missing_polar


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------

def plot_record(rec: Record, cfg: QCConfig, plot_dir: str) -> List[str]:
    # 为一条记录生成概览图 PNG，并返回生成文件的路径。不再生成时频图。
    if rec.raw is None:
        return []
    os.makedirs(plot_dir, exist_ok=True)
    written: List[str] = []
    raw = rec.raw
    fs = raw.fs_measured
    t0 = raw.t0
    diag_plot = getattr(raw, "timestamp_diag", None) or {}
    t_actual = diag_plot.get("t_cum_s")
    if t_actual is not None:
        try:
            t_actual = np.asarray(t_actual, dtype=np.float64)
        except (TypeError, ValueError):
            t_actual = np.array([])
        if len(t_actual) != len(raw.green):
            t_actual = np.array([])
    else:
        t_actual = np.array([])
    if len(t_actual):
        t_s = t_actual
        duration_s = float(t_s[-1] + 1.0 / fs)
        use_actual_time = True
    else:
        t_s = raw.sample_t - raw.sample_t[0]
        duration_s = float(raw.duration_s)
        use_actual_time = False

    # 2 列布局：
    # 左列：QC 段 raw PPG / raw ACC X / raw ACC Y / raw ACC Z（按时间戳裁剪后的完整 QC 段）
    # 右列：raw PPG zoom / filtered PPG zoom / Polar HR（金标）/ Spectrum
    bp_wide = _bandpass(raw.green, fs, 0.4, 5.0)
    bp_hr = _bandpass(raw.green, fs, 0.55, 3.5)

    # 放大窗口不要取开头：起始阶段很容易有不稳定/瞬态。正常记录从第 60 s
    # 开始取 20 s；如果记录不足 80 s，则取最后 20 s（记录很短时从头开始）。
    zoom_len_s = min(20.0, duration_s)
    if duration_s >= 80.0:
        zoom_start_s = 60.0
    else:
        zoom_start_s = max(0.0, duration_s - zoom_len_s)
    zoom_start_s = (
        min(60.0, max(0.0, duration_s - zoom_len_s))
        if duration_s >= 80.0 else max(0.0, duration_s - zoom_len_s)
    )
    if use_actual_time:
        zoom_start_idx = int(np.searchsorted(t_s, zoom_start_s, side="left"))
        zoom_end_idx = int(np.searchsorted(t_s, min(duration_s, zoom_start_s + zoom_len_s), side="right"))
    else:
        zoom_start_idx = min(len(raw.green), int(round(zoom_start_s * fs)))
        zoom_end_idx = min(len(raw.green), zoom_start_idx + int(round(zoom_len_s * fs)))
    if zoom_end_idx <= zoom_start_idx:
        zoom_start_idx = 0
        zoom_end_idx = min(len(raw.green), int(round(zoom_len_s * fs)))
    zoom_t = t_s[zoom_start_idx:zoom_end_idx]
    zoom_raw = raw.green[zoom_start_idx:zoom_end_idx]
    zoom_wide = bp_wide[zoom_start_idx:zoom_end_idx]
    zoom_hr = bp_hr[zoom_start_idx:zoom_end_idx]
    zoom_start_actual = float(zoom_t[0]) if len(zoom_t) else 0.0
    zoom_end_actual = float(zoom_t[-1]) if len(zoom_t) else 0.0
    zoom_title = f"zoom, {zoom_start_actual:.0f}-{zoom_end_actual:.0f} s"

    fig, axes = plt.subplots(4, 2, figsize=(16, 15))
    verdict = str(rec.summary.get("conclusion", rec.status))
    sample_tag = str(rec.summary.get("sample_tag", "") or "")
    tag_txt = (f" [{sample_tag}]"
               if sample_tag and sample_tag not in ("优质", verdict)
               else "")
    def _fdur(key: str, fallback: Any = None) -> Optional[float]:
        for v in (rec.summary.get(key), fallback):
            try:
                fv = float(v)
                if np.isfinite(fv) and fv > 0:
                    return fv
            except (TypeError, ValueError):
                pass
        return None

    ring_file_d = _fdur("ring_file_duration_s",
                        getattr(rec, "original_timestamp_span_s",
                                getattr(rec, "original_duration_s", None)))
    ring_actual_d = _fdur("ring_actual_duration_s",
                          getattr(rec, "original_duration_s", None))
    ring_qc_d = _fdur("ring_qc_duration_s", None)
    if ring_file_d is not None:
        dur_txt = f"戒指 {ring_file_d:.0f} s"
        if ring_actual_d is not None and abs(ring_file_d - ring_actual_d) >= 1.0:
            dur_txt += f"（有效样本 {ring_actual_d:.0f} s）"
        if ring_qc_d is not None and abs(ring_file_d - ring_qc_d) >= 1.0:
            dur_txt += f" / QC段 {ring_qc_d:.0f} s"
    else:
        dur_txt = f"QC段 {duration_s:.0f} s"
    title = (f"记录 {rec.folder} - raw green, {dur_txt} "
             f"（实测 {fs:.2f} Hz，{verdict}{tag_txt}）")

    # ---- 左列：当前 QC 段完整原始 PPG + 三轴 ACC（不裁剪后再全画；按 trim 截取） ----
    ax = axes[0, 0]
    ax.plot(t_s, raw.green, lw=0.7, color="#1f77b4")
    ax.set_title(title, fontsize=10, pad=14)
    ax.set_ylabel("raw PPG")
    ax.set_xlabel("time (s)")
    ax.grid(alpha=0.25)
    ax.set_xlim(0.0, duration_s)
    ax.ticklabel_format(style="plain", axis="y", useOffset=False)

    for row, (col, name, color) in enumerate((
        (0, "ACC X raw", "#ff7f0e"),
        (1, "ACC Y raw", "#2ca02c"),
        (2, "ACC Z raw", "#9467bd"),
    ), start=1):
        ax = axes[row, 0]
        ax.plot(t_s, raw.acc[:, col], lw=0.7, color=color)
        ax.set_title(name)
        ax.set_ylabel("ACC (mg)")
        ax.set_xlabel("time (s)")
        ax.grid(alpha=0.25)
        ax.set_xlim(0.0, duration_s)

    # ---- 右列：PPG 放大、滤波、金标、频谱 ----
    ax = axes[0, 1]
    ax.plot(zoom_t, zoom_raw, lw=0.8, color="#1f77b4")
    ax.set_title(f"raw green {zoom_title}")
    ax.set_ylabel("raw PPG")
    ax.set_xlabel("time (s)")
    ax.grid(alpha=0.25)
    ax.set_xlim(zoom_start_actual, zoom_end_actual)
    ax.ticklabel_format(style="plain", axis="y", useOffset=False)

    ax = axes[1, 1]
    ax.plot(zoom_t, zoom_wide, lw=0.7, color="#1f77b4", alpha=0.65,
            label="0.4-5 Hz")
    ax.plot(zoom_t, zoom_hr, lw=0.9, color="#d62728",
            label="0.55-3.5 Hz")
    peaks, _ = signal.find_peaks(
        zoom_hr, distance=int(0.4 * fs),
        prominence=max(1e-12, 0.3 * np.std(zoom_hr)),
    )
    ax.plot(zoom_t[peaks], zoom_hr[peaks], "k.", ms=4, label="HR peaks")
    ax.set_title(f"filtered PPG {zoom_title}")
    ax.set_ylabel("filtered")
    ax.set_xlabel("time (s)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_xlim(zoom_start_actual, zoom_end_actual)

    ax = axes[2, 1]
    if rec.polar is not None and rec.polar.start_epoch is not None:
        pt = rec.polar.start_epoch + rec.polar.t - t0
        ax.plot(pt, rec.polar.hr, lw=1.2, color="#d62728")
        polar_dur = np.nan
        try:
            polar_dur = float(rec.polar.duration_s)
        except (TypeError, ValueError):
            pass
        p_title = "Polar HR (gold standard"
        if np.isfinite(polar_dur) and polar_dur > 0:
            p_title += f", {polar_dur:.0f} s"
        p_title += ")"
        ax.set_title(p_title)
        ax.set_ylabel("bpm")
        ax.set_xlabel("time (s)")
        ax.grid(alpha=0.25)
        ax.set_xlim(0.0, duration_s)
    else:
        ax.text(0.5, 0.5, "no Polar file", ha="center", va="center")
        ax.set_axis_off()

    ax = axes[3, 1]
    f, p_raw = signal.periodogram(signal.detrend(raw.green), fs=fs)
    _, p_wide = signal.periodogram(bp_wide, fs=fs)
    _, p_hr = signal.periodogram(bp_hr, fs=fs)
    m = (f >= 0.5) & (f <= 4.0)
    fft_hr = float(60.0 * f[m][np.argmax(p_hr[m])]) if np.any(m) else float("nan")
    ax.semilogy(f[m], p_raw[m], label="raw", alpha=0.6)
    ax.semilogy(f[m], p_wide[m], label="0.4-5 Hz")
    ax.semilogy(f[m], p_hr[m], label="0.55-3.5 Hz")
    ax.axvline(fft_hr / 60.0, color="k", ls="--", lw=0.8,
               label=f"FFT {fft_hr:.1f} bpm")
    ax.set_title("Spectrum")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("PSD")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    p1 = os.path.join(plot_dir, f"record_{rec.folder}_overview.png")
    fig.savefig(p1, dpi=130)
    plt.close(fig)
    written.append(p1)
    return written


def plot_timestamp(rec: Record, cfg: QCConfig, plot_dir: str) -> List[str]:
    """时间戳诊断图（参考睡眠 QC 样式）：
    上图：原始时间戳顺序（elapsed time vs sample index，正常应近似直线）；
    下图：相邻样本时间间隔 Δ seconds vs Clock time，仅 > 阈值（默认 1 s）标红。
    """
    import matplotlib.dates as mdates
    from matplotlib.ticker import FuncFormatter

    raw = rec.raw
    if raw is None:
        return []
    os.makedirs(plot_dir, exist_ok=True)
    s = rec.summary or {}
    diag = getattr(raw, "timestamp_diag", None) or {}
    t_step = np.asarray(diag.get("t_step_s", []), dtype=np.float64)
    dt_ms = np.asarray(diag.get("dt_ms", []), dtype=np.float64)
    gap_mask = np.asarray(diag.get("gap_mask", []), dtype=bool)
    t_cum = np.asarray(diag.get("t_cum_s", []), dtype=np.float64)
    thr_s = float(diag.get("gap_threshold_s",
                           getattr(cfg, "time_gap_threshold_s", 1.0)))
    base_s = float(diag.get("base_dt_ms", 1000.0 / max(1e-9, raw.fs_measured))) / 1000.0
    if len(t_step) == 0:
        t_rel = raw.sample_t - raw.sample_t[0]
        t_step = t_rel[1:]
        dt_ms = np.diff(t_rel) * 1000.0
        gap_mask = np.zeros(len(dt_ms), dtype=bool)
        t_cum = t_rel
    dt_s = dt_ms / 1000.0

    def _num(key: str, default: float = 0.0) -> float:
        try:
            v = float(s.get(key))
            return v if np.isfinite(v) else default
        except (TypeError, ValueError):
            return default

    loss_s = _num("time_loss_s")
    loss_frac = _num("time_loss_frac")
    gap_count = int(_num("time_gap_count"))
    short_count = int(_num("time_short_gap_count"))
    max_gap_s = _num("time_gap_max_s")
    missing_samples = int(_num("missing_samples"))

    fig, axes = plt.subplots(2, 1, figsize=(15, 8.5),
                             gridspec_kw={"height_ratios": [1.15, 1.0]})
    t0 = float(raw.t0)
    n_pts = len(t_cum)
    # ---- 上图：原始时间戳顺序（纵轴统一用秒） ----
    ax = axes[0]
    if n_pts:
        elapsed_s = t_cum.astype(np.float64)
        ax.plot(np.arange(n_pts), elapsed_s, lw=1.0, color="#1f77b4")
        ax.set_ylim(0.0, max(1e-9, float(np.nanmax(elapsed_s))) * 1.05)
        start_dt = datetime.fromtimestamp(t0, TZ)
        end_dt = datetime.fromtimestamp(t0 + float(t_cum[-1]), TZ)
        range_txt = (f"{start_dt:%Y-%m-%d %H:%M:%S}–{end_dt:%H:%M:%S} "
                     f"({float(t_cum[-1]):.1f} s)")
    else:
        range_txt = "no timestamp data"
    ax.set_title("原始时间戳顺序（正常应是一条近似直线）", fontsize=11)
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Elapsed time (s)")
    ax.grid(alpha=0.25)
    info_txt = (f"{range_txt}\n"
                f"样本 {n_pts} | 缺口 >{thr_s:g}s: {gap_count} 次"
                f"（{loss_s:.2f}s, {loss_frac * 100:.2f}%） | "
                f"≤{thr_s:g}s 间隔: {short_count} 次（视为正常）\n"
                f"缺失样本 {missing_samples} | 最大缺口 {max_gap_s:.2f}s")
    ax.text(0.01, 0.97, info_txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=9, bbox=dict(boxstyle="round", facecolor="white",
                                  alpha=0.88, edgecolor="#bbbbbb"))

    # ---- 下图：相邻时间间隔 Δ seconds vs 时钟时间 ----
    ax = axes[1]
    valid = np.isfinite(dt_s) & (dt_s > 0) & (len(t_step) == len(dt_s))
    if len(t_step) and len(dt_s) == len(t_step):
        # 用本地时钟（北京时间）的 naive datetime 作图，避免 DateFormatter 按 UTC 显示偏移 8 小时
        clock_dt = [datetime.fromtimestamp(float(t0 + x), TZ).replace(tzinfo=None)
                    for x in t_step]
        x_num = mdates.date2num(clock_dt)
        ax.plot(x_num[valid], dt_s[valid], lw=0.6, color="#1f77b4",
                alpha=0.85, label="Δ seconds")
        gap_valid = valid & gap_mask
        ax.scatter(x_num[gap_valid], dt_s[gap_valid], s=26, color="red",
                   zorder=5, label=f"gap > {thr_s:g}s")
        span_s = float(t_cum[-1]) if len(t_cum) else 0.0
        if span_s <= 300.0:
            ax.xaxis.set_major_locator(mdates.SecondLocator(bysecond=range(0, 60, 30)))
        elif span_s <= 1200.0:
            ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=1))
        elif span_s <= 3600.0:
            ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=2))
        else:
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
        ax.tick_params(axis="x", labelsize=8)
    else:
        ax.scatter([], [], color="red", label=f"gap > {thr_s:g}s")
    ax.axhline(thr_s, color="red", ls="--", lw=0.8, alpha=0.8)
    ax.set_yscale("log")
    pos_vals = dt_s[np.isfinite(dt_s) & (dt_s > 0)]
    lo = max(1e-5, min(float(base_s) * 0.6,
                       float(np.min(pos_vals)) * 0.8 if pos_vals.size else base_s * 0.6))
    hi = max(thr_s * 2.2, float(np.max(pos_vals)) * 1.5 if pos_vals.size else thr_s * 2.2)
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("Δ seconds")
    ax.set_xlabel("Clock time")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(f"记录 {rec.folder} 时间戳诊断（原始顺序）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(plot_dir, f"record_{rec.folder}_timestamp.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return [out]


def plot_dataset(records: List[Record], cfg: QCConfig, out_path: str) -> None:
    # 绘制数据集级散点图：HR 可观测性与污染关系、记录时长与采样率。
    ok = [r for r in records if r.summary.get("hr_ratio_median") is not None]
    if not ok:
        # 没有 Polar 时仍生成时长/采样率汇总图
        if not records:
            return
        fig, ax = plt.subplots(figsize=(12, 4.5))
        xpos = np.arange(len(records))
        folders = [str(r.folder) for r in records]
        durations = [r.summary.get("raw_duration_s", np.nan) / 60.0 for r in records]
        fs_vals = [r.summary.get("fs_measured", np.nan) for r in records]
        ax.bar(xpos, durations, color="#1f77b4", alpha=0.7, label="时长 (min)")
        ax.set_xticks(xpos)
        ax.set_xticklabels(folders, rotation=90, fontsize=7)
        ax.set_xlabel("记录")
        ax.set_ylabel("时长 (min)", color="#1f77b4")
        ax2 = ax.twinx()
        ax2.plot(xpos, fs_vals, "o-", color="#d62728", ms=3, lw=0.8, label="实测 fs")
        ax2.axhline(cfg.nominal_fs, color="gray", ls="--", lw=0.8)
        ax2.set_ylabel("实测 fs (Hz)", color="#d62728")
        ax.set_title("记录时长与实测采样率（未提供 Polar，跳过 HR 面板）")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_path, dpi=130)
        plt.close(fig)
        return
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    colors = {"A": "#2ca02c", "B": "#ff7f0e", "C": "#d62728"}
    for tier in ("A", "B", "C"):
        sub = [r for r in ok if r.tier == tier]
        if not sub:
            continue
        x = [r.summary.get("hr_ratio_median", np.nan) for r in sub]
        y = [r.summary.get("oracle_within5_pct", np.nan) for r in sub]
        axes[0].scatter(x, y, c=colors[tier], label=f"tier {tier}", s=42, alpha=0.85)
        for r in sub:
            axes[0].annotate(r.folder, (r.summary.get("hr_ratio_median", 0),
                                        r.summary.get("oracle_within5_pct", 0)),
                             fontsize=7, alpha=0.7,
                             xytext=(3, 3), textcoords="offset points")
    axes[0].margins(x=0.08, y=0.08)
    axes[0].axvline(cfg.hr_ratio_warn, color="gray", ls="--", lw=0.8)
    axes[0].set_xlabel("HR 频带/峰值功率比中位数")
    axes[0].set_ylabel("最优峰在 ±5 bpm 内 (%)")
    axes[0].set_title("HR 可观测性（越高越容易）")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    for tier in ("A", "B", "C"):
        sub = [r for r in ok if r.tier == tier]
        if not sub:
            continue
        x = [r.summary.get("gait_match_frac", np.nan) * 100 for r in sub]
        y = [r.summary.get("hr_ratio_median", np.nan) for r in sub]
        axes[1].scatter(x, y, c=colors[tier], s=42, alpha=0.85)
    axes[1].axhline(cfg.hr_ratio_warn, color="gray", ls="--", lw=0.8)
    axes[1].set_xlabel("步态匹配窗口 (%)")
    axes[1].set_ylabel("HR 功率比中位数")
    axes[1].set_title("步态污染与 HR 可见性")
    axes[1].grid(alpha=0.25)

    folders = [str(r.folder) for r in records]
    xpos = np.arange(len(records))
    durations = [r.summary.get("raw_duration_s", np.nan) / 60.0 for r in records]
    fs_vals = [r.summary.get("fs_measured", np.nan) for r in records]
    ax = axes[2]
    ax.bar(xpos, durations, color="#1f77b4", alpha=0.7, label="时长 (min)")
    ax.set_xlabel("记录")
    ax.set_ylabel("时长 (min)", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.set_xticks(xpos)
    ax.set_xticklabels(folders, rotation=90, fontsize=7)
    ax2 = ax.twinx()
    ax2.plot(xpos, fs_vals, "o-", color="#d62728", ms=3, lw=0.8, label="实测 fs")
    ax2.axhline(cfg.nominal_fs, color="gray", ls="--", lw=0.8)
    ax2.set_ylabel("实测 fs (Hz)", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax.set_title("记录时长与实测采样率")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 输出文件生成
# ---------------------------------------------------------------------------

SUMMARY_COLUMNS = [
    "folder", "status", "tier", "file_usable",
    "conclusion", "grade", "overall_score",
    "completeness_pct", "ppg_score", "acc_score", "elapsed_s",
    "raw_missing", "polar_missing", "reasons", "warnings",
    "raw_file", "raw_format", "source_file", "polar_file", "polar_used", "pair_offset_s",
    "raw_rows", "raw_packets", "raw_duration_s", "fs_measured", "fs_claimed", "fs_ratio",
    "raw_time_format", "time_normalized", "preprocessed_raw_path",
    "preprocessed_polar_path",
    "ppg_nan_frac", "acc_nan_frac", "saturation_frac", "freeze_frac", "freeze_max_s",
    "missing_packets", "missing_packet_frac",
    "raw_start", "raw_end",
    "polar_samples", "polar_duration_s", "polar_start",
    "polar_name_meta_diff_s",
    "polar_hr_min", "polar_hr_max", "polar_hr_mean", "polar_hr_nan", "polar_hr_zero",
    "raw_minus_polar_s", "polar_coverage_frac",
    "n_windows", "win_sec", "hop_sec",
    "usable_frac", "bad_window_frac", "contaminated_frac", "gait_match_frac",
    "hr_observable_frac", "hr_weak_frac", "spec_flat_frac",
    "flag_dc_frac", "flag_flat_frac", "flag_acc_low_frac", "flag_acc_high_frac",
    "flag_coh_frac", "flag_gait_frac",
    "acdc_median", "flat_frac_median", "ppg_peak_snr_median",
    "spectral_entropy_median", "spectral_entropy_p90",
    "acc_std_mg_median", "coh_max_median", "coh_at_acc_median", "gait_overlap_median",
    "hr_ratio_median", "hr_ratio_p25", "hr_snr_median",
    "dom_within5_pct", "dom_within10_pct",
    "oracle_within5_pct", "oracle_within10_pct", "oracle_err_median",
    "ppg_peak_bpm_median", "acc_peak_hz_median",
    "psd_hr_bpm_median", "acf_hr_bpm_median", "psd_snr_db_median",
    "acc_rms_median", "anc_psd_hr_bpm_median", "anc_energy_ratio_median",
    "ppg_acc_coherence_median", "motion_flag_frac",
    "hf_noise_ratio_median", "hf_noise_ratio_p90",
    "spike_count_median", "impulse_frac", "impulse_window_count",
    "temp_col", "temp_nonnull", "temp_min", "temp_max", "temp_mean", "temp_std",
    "temp_mean_median", "temp_std_median", "temp_missing_frac", "temp_slope_median",
    "n_issues", "n_fail", "n_warn", "issues",
]


def _summary_frame(records: List[Record]) -> pd.DataFrame:
    rows = [r.summary for r in records]
    df = pd.DataFrame(rows)
    for c in SUMMARY_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    return df[SUMMARY_COLUMNS]


def write_outputs(records: List[Record], cfg: QCConfig,
                  missing_polar: List[str], started_at: str,
                  total_elapsed_s: float) -> Dict[str, Any]:
    out_dir = cfg.out_dir
    win_dir = os.path.join(out_dir, "qc_windows")
    plot_dir = os.path.join(out_dir, "qc_plots")
    os.makedirs(win_dir, exist_ok=True)
    if cfg.make_plots:
        os.makedirs(plot_dir, exist_ok=True)

    # 逐窗口 QC 指标 CSV
    for r in records:
        if r.windows is not None and not r.windows.empty:
            p = os.path.join(win_dir, f"record_{r.folder}_windows.csv")
            r.windows.to_csv(p, index=False, encoding="utf-8-sig")

    summary = _summary_frame(records)
    summary_path = os.path.join(out_dir, "qc_summary.csv")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    # 特征字典：明确哪些列和 HR v1.2 完全同源，哪些是 QC 专用指标。
    window_cols = []
    for r in records:
        if r.windows is not None and not r.windows.empty:
            window_cols = list(r.windows.columns)
            break
    manifest = []
    for name in window_cols:
        source = ("HR_v1.2_shared" if name in HRV12_FEATURE_NAMES
                  else "QC_v2")
        manifest.append({"feature": name, "source": source,
                         "file": "qc_windows/*.csv"})
    pd.DataFrame(manifest).to_csv(
        os.path.join(out_dir, "qc_feature_manifest.csv"),
        index=False, encoding="utf-8-sig",
    )

    # 数据集级结构化报告对象
    status_counts = summary["status"].value_counts().to_dict()
    tier_counts = summary["tier"].value_counts().to_dict()
    conclusion_counts = (summary["conclusion"].value_counts().to_dict()
                         if "conclusion" in summary.columns else {})
    grade_counts = (summary["grade"].value_counts().to_dict()
                    if "grade" in summary.columns else {})
    report: Dict[str, Any] = {
        "generated_at": datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %z"),
        "started_at": started_at,
        "total_elapsed_s": finite(total_elapsed_s),
        "config_path": cfg.config_path,
        "paths": {
            "input_root": cfg.root,
            "raw_subdir": cfg.raw_subdir,
            "polar_subdir": cfg.polar_subdir,
            "output_dir": cfg.out_dir,
            "preprocess_dir": cfg.preprocess_dir,
        },
        "config": to_py(asdict(cfg)),
        "overall": {
            "n_records": len(records),
            "status_counts": {str(k): int(v) for k, v in status_counts.items()},
            "tier_counts": {str(k): int(v) for k, v in tier_counts.items()},
            "conclusion_counts": {str(k): int(v) for k, v in conclusion_counts.items()},
            "grade_counts": {str(k): int(v) for k, v in grade_counts.items()},
            "polar_available": bool(cfg.polar_available),
            "n_raw_files": sum(1 for r in records if r.raw is not None),
            "n_polar_files": sum(1 for r in records if r.polar is not None),
            "n_preprocessed_raw": sum(1 for r in records
                                     if r.raw is not None and r.raw.preprocessed_path),
            "n_preprocessed_polar": sum(1 for r in records
                                        if r.polar is not None
                                        and r.polar.stats.get("preprocessed_polar_path")),
            "missing_polar_folders": missing_polar,
        },
        "records": [],
    }
    for r in records:
        entry = {
            "folder": r.folder,
            "status": r.status,
            "tier": r.tier,
            "raw_path": r.raw_path,
            "firmware_checks": r.firmware_checks,
            "polar_path": r.polar_path,
            "polar_used": to_py(r.summary.get("polar_used", 0)),
            "pair_offset_s": to_py(r.pair_offset_s),
            "summary": to_py(r.summary),
            "issues": to_py(r.issues),
        }
        if r.raw is not None:
            entry["raw_stats"] = to_py(r.raw.stats)
        if r.polar is not None:
            entry["polar_stats"] = to_py(r.polar.stats)
        report["records"].append(entry)

    json_path = os.path.join(out_dir, "qc_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(to_py(report), f, ensure_ascii=False, indent=2)

    # 图表
    plot_paths: List[str] = []
    if cfg.make_plots:
        for r in records:
            try:
                plot_paths.extend(plot_record(r, cfg, plot_dir))
            except Exception as e:
                r.issues.append(_issue("INFO", "PLOT_FAILED", f"绘图失败：{e}"))
        try:
            ds = os.path.join(out_dir, "qc_dataset_summary.png")
            plot_dataset(records, cfg, ds)
            if os.path.exists(ds):
                plot_paths.append(ds)
        except Exception:
            pass

    # Markdown 报告
    md_path = os.path.join(out_dir, "qc_report.md")
    write_markdown(report, summary, missing_polar, cfg, md_path)

    return dict(summary_csv=summary_path, summary_json=json_path,
                report_md=md_path, plots=plot_paths)


def write_markdown(report: Dict[str, Any], summary: pd.DataFrame,
                   missing_polar: List[str], cfg: QCConfig, path: str) -> None:
    o = report["overall"]
    lines: List[str] = []
    add = lines.append

    def fmt(v: Any, spec: str = ".2f", dash: str = "—") -> str:
        try:
            if v is None or not np.isfinite(float(v)):
                return dash
            return format(float(v), spec)
        except Exception:
            return dash

    def grade_of(score: Any) -> str:
        try:
            return _grade(float(score), cfg)
        except Exception:
            return "—"

    add("# 运动心率数据QC报告")
    add("")
    add(f"开始时间：{report.get('started_at', '—')}")
    add(f"数据组数量：{o['n_records']}")
    add(f"总耗时：{fmt(report.get('total_elapsed_s'), '.2f')} 秒")
    add(f"结束时间：{report.get('generated_at', '—')}")
    add("")
    add("## 全局汇总")
    add("")

    if "conclusion" in summary.columns:
        available = summary[summary["conclusion"] == "可用"]
        attention = summary[summary["conclusion"] == "需关注"]
        unusable = summary[summary["conclusion"] == "不可用"]
    else:
        available = attention = unusable = summary.iloc[0:0]

    add(f"### 可用数据（{len(available)}）")
    if len(available):
        for _, row in available.iterrows():
            add(f"- {row['folder']}（总评 {fmt(row.get('overall_score'), '.1f')}，"
                f"完整性 {fmt(row.get('completeness_pct'), '.1f')}%，"
                f"PPG {fmt(row.get('ppg_score'), '.1f')}，"
                f"ACC {fmt(row.get('acc_score'), '.1f')}）")
    else:
        add("- 无")
    add("")

    add(f"### 需关注数据（{len(attention)}）")
    if len(attention):
        for _, row in attention.iterrows():
            warn = str(row.get("warnings", "") or "").strip()
            add(f"- {row['folder']}（总评 {fmt(row.get('overall_score'), '.1f')}）"
                + (f"：{warn}" if warn else ""))
    else:
        add("- 无")
    add("")

    add(f"### 不可用数据（{len(unusable)}）")
    if len(unusable):
        for _, row in unusable.iterrows():
            reason = str(row.get("reasons", "") or "").strip()
            add(f"- {row['folder']}：{reason or '原因未记录'}")
    else:
        add("- 无")
    add("")

    add(f"### 缺少 Polar 金标（{len(missing_polar)}）")
    if missing_polar:
        for name in missing_polar:
            add(f"- {name}（只做原始信号 QC，未计算 HR 误差）")
    else:
        add("- 无")
    add("")

    add("## 具体信息如下")
    add("")
    for r in report["records"]:
        s = r.get("summary", {})
        folder = r.get("folder", "")
        raw_file = s.get("raw_file", "") or "—"
        polar_file = s.get("polar_file", "") or "—"
        add(f"### 【组别】{folder}")
        add("")
        add(f"- 原始文件：`{raw_file}`")
        add(f"- Polar 文件：`{polar_file}`")
        add("")

        add("#### 【固件配置前置检查】")
        checks = r.get("firmware_checks")
        if not checks:
            add("- 无可核验的原始信号字段。")
        elif any(item["rows"] for item in checks):
            for item in checks:
                if item["rows"]:
                    spans = "、".join(f"{a}–{b}" if a != b else str(a) for a, b in item["rows"])
                    add(f"- **1级信号质量问题** · {item['signal']} 应为 {item['expected']}，"
                        f"原始 CSV 第 {spans} 行不符合要求，请固件侧排查解决。")
        else:
            add("- 已检查字段均符合固件规定的整数格式和数值范围。")
        add("")
        add("#### 【数据完整性】")
        if s.get("raw_missing"):
            add("- **缺少戒指原始数据**")
        else:
            add(f"- 总体完整度：{fmt(s.get('completeness_pct'), '.2f')}%")
            add(f"- 有效采样率：{fmt(s.get('fs_measured'), '.2f')} Hz"
                f"（配置 {cfg.nominal_fs:g} Hz）")
            add(f"- 数据时长：{fmt(s.get('raw_duration_s'), '.1f')} 秒")
            add(f"- 丢包率：{fmt((s.get('missing_packet_frac') or 0) * 100, '.3f')}%")
            add(f"- PPG NaN：{fmt((s.get('ppg_nan_frac') or 0) * 100, '.3f')}%；"
                f"ACC NaN：{fmt((s.get('acc_nan_frac') or 0) * 100, '.3f')}%")
        add("")

        add("#### 【PPG 信号质量】")
        if s.get("raw_missing"):
            add("- 无原始数据")
        else:
            add(f"- 平坦线比例中位数：{fmt((s.get('flat_frac_median') or 0) * 100, '.2f')}%")
            add(f"- 饱和比例：{fmt((s.get('saturation_frac') or 0) * 100, '.2f')}%")
            add(f"- AC/DC 中位数：{fmt(s.get('acdc_median'), '.5f')}")
            add(f"- 频谱熵中位数：{fmt(s.get('spectral_entropy_median'), '.3f')}")
            add(f"- PPG 主峰 SNR 中位数：{fmt(s.get('ppg_peak_snr_median'), '.2f')}")
            add(f"- 综合得分：{fmt(s.get('ppg_score'), '.1f')}"
                f"（{grade_of(s.get('ppg_score'))}）")
        add("")

        add("#### 【ACC 信号质量】")
        if s.get("raw_missing"):
            add("- 无原始数据")
        else:
            add(f"- ACC 标准差中位数：{fmt(s.get('acc_std_mg_median'), '.1f')} mg")
            add(f"- 冻结占比：{fmt((s.get('freeze_frac') or 0) * 100, '.3f')}%")
            add(f"- 最长冻结：{fmt(s.get('freeze_max_s'), '.2f')} 秒")
            add(f"- 综合得分：{fmt(s.get('acc_score'), '.1f')}"
                f"（{grade_of(s.get('acc_score'))}）")
        add("")

        add("#### 【运动心率专项】")
        if s.get("raw_missing"):
            add("- 缺少戒指原始数据，未计算运动专项指标")
        elif s.get("polar_missing"):
            add("- 缺少 Polar 金标，未做金标准检查")
        else:
            add(f"- 步态污染窗口：{fmt((s.get('gait_match_frac') or 0) * 100, '.1f')}%")
            add(f"- HR 可观测窗口：{fmt((s.get('hr_observable_frac') or 0) * 100, '.1f')}%")
            add(f"- HR 偏弱窗口：{fmt((s.get('hr_weak_frac') or 0) * 100, '.1f')}%")
            add(f"- PPG-ACC 相干中位数：{fmt(s.get('coh_max_median'), '.3f')}")
            add(f"- Polar 覆盖率：{fmt((s.get('polar_coverage_frac') or 0) * 100, '.1f')}%")
            add(f"- 时钟偏移：{fmt(s.get('raw_minus_polar_s'), '+.1f')} 秒")
        add("")

        add(f"**结论：{s.get('conclusion', '—')}（{s.get('grade', '—')}，"
            f"总评 {fmt(s.get('overall_score'), '.1f')}）**")
        if s.get("reasons"):
            add(f"- 不可用原因：{s['reasons']}")
        if s.get("warnings"):
            add(f"- 提示：{s['warnings']}")
        add(f"- 本组耗时：{fmt(s.get('elapsed_s'), '.2f')} 秒")
        add("")

    add("## 判定说明")
    add("")
    add("| 维度 | 主要指标 | 不可用/告警条件 |")
    add("|---|---|---|")
    add("| 数据完整性 | 完整度、实测采样率、时长、丢包、NaN | 完整度 < "
        f"{cfg.completeness_unusable_pct:g}% 或时长 < {cfg.min_duration_s:g}s → 不可用 |")
    add("| PPG 信号质量 | 平坦线、饱和、AC/DC、频谱熵、主峰 SNR | PPG 得分 < "
        f"{cfg.ppg_usable_score:g} → 不可用 |")
    add("| ACC 信号质量 | NaN、ACC 标准差、冻结占比、最长冻结 | ACC 得分 < "
        f"{cfg.acc_usable_score:g} 或冻结 ≥ {cfg.freeze_fail_s:g}s → 不可用 |")
    add("| 运动心率专项 | 步态污染、HR 可观测、HR 偏弱、PPG-ACC 相干 | 只告警，不单独判不可用 |")
    add("")
    add(f"评分分级：优秀 ≥ {cfg.grade_excellent:g}，良好 ≥ {cfg.grade_good:g}，"
        f"需关注 ≥ {cfg.grade_attention:g}，否则不可用。")
    add("")
    add("> 指标是硬件/信号质量筛查，不是心率算法精度阈值；"
        "运动心率专项只用于提示，不把污染直接等同于坏数据。")
    add("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# 命令行接口
# ---------------------------------------------------------------------------

def build_config(argv: Optional[List[str]] = None) -> QCConfig:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(
        description="运动心率数据 QC 检查（原始戒指 PPG/ACC，Polar 可选）。")
    ap.add_argument("--config", default=None,
                    help="JSON 配置文件；默认读取脚本同目录下的 qc_config.json")
    ap.add_argument("--root", default=None, help="数据根目录（包含多个受试者/数据组文件夹）")
    ap.add_argument("--out", default=None, help="QC 报告输出目录")
    ap.add_argument("--folder", default=None,
                    help="只处理第 N 组（按文件夹名排序，从 1 开始）")
    ap.add_argument("--nominal-fs", type=float, default=None,
                    help="厂家标称采样率（仅用于比较；DSP 始终使用实测值）")
    ap.add_argument("--packet-rows", type=int, default=None,
                    help="每个原始数据包的行数")
    ap.add_argument("--win-sec", type=float, default=None, help="QC 窗口长度（秒）")
    ap.add_argument("--hop-sec", type=float, default=None, help="QC 滑窗步长（秒）")
    ap.add_argument("--hr-lo", type=float, default=None, help="HR 搜索下限（bpm）")
    ap.add_argument("--hr-hi", type=float, default=None, help="HR 搜索上限（bpm）")
    ap.add_argument("--max-records", "--max-folders", dest="max_records",
                    type=int, default=None, help="最多处理多少条原始记录")
    ap.add_argument("--no-plots", action="store_true", help="跳过 PNG 图表生成")
    ap.add_argument("--no-preprocess", action="store_true",
                    help="不写出 preprocess_data 预处理副本")
    args = ap.parse_args(argv)

    config_path = args.config
    if config_path is None:
        candidate = os.path.join(script_dir, "qc_config.json")
        if os.path.isfile(candidate):
            config_path = candidate

    data: Dict[str, Any] = {}
    cfg = QCConfig()
    if config_path:
        config_path = os.path.abspath(config_path)
        if not os.path.isfile(config_path):
            ap.error(f"找不到配置文件：{config_path}")
        data = load_json_config(config_path)
        cfg.config_path = config_path
        apply_config_file(cfg, data, os.path.dirname(config_path))

    # 命令行覆盖
    if args.root is not None:
        cfg.root = os.path.abspath(args.root)
    if args.out is not None:
        cfg.out_dir = os.path.abspath(args.out)
    if args.folder is not None:
        cfg.folder = str(args.folder)
    if args.max_records is not None:
        cfg.max_records = args.max_records
    if args.nominal_fs is not None:
        cfg.nominal_fs = float(args.nominal_fs)
    if args.packet_rows is not None:
        cfg.packet_rows = int(args.packet_rows)
    if args.win_sec is not None:
        cfg.win_sec = float(args.win_sec)
    if args.hop_sec is not None:
        cfg.hop_sec = float(args.hop_sec)
    if args.hr_lo is not None:
        cfg.hr_lo_bpm = float(args.hr_lo)
        if _cfg_get(data, "window_checks.band_lo_hz", None) is None:
            cfg.band_lo_hz = max(0.3, cfg.hr_lo_bpm / 60.0 * 0.75)
    if args.hr_hi is not None:
        cfg.hr_hi_bpm = float(args.hr_hi)
        if _cfg_get(data, "window_checks.band_hi_hz", None) is None:
            cfg.band_hi_hz = min(5.0, cfg.hr_hi_bpm / 60.0 * 1.25)
    if args.no_plots:
        cfg.make_plots = False
    if args.no_preprocess:
        cfg.write_preprocessed_data = False

    if not cfg.root:
        ap.error("请通过 --config 提供 paths.input_root，或使用 --root 指定数据根目录")
    if not cfg.out_dir:
        cfg.out_dir = os.path.join(cfg.root, "qc_out")
    if not cfg.preprocess_dir:
        cfg.preprocess_dir = os.path.join(cfg.out_dir, "preprocess_data")
    cfg.root = os.path.abspath(cfg.root)
    cfg.out_dir = os.path.abspath(cfg.out_dir)
    cfg.preprocess_dir = os.path.abspath(cfg.preprocess_dir)
    return cfg


def main(argv: Optional[List[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    cfg = build_config(argv)
    if not os.path.isdir(cfg.root):
        print(f"错误：数据根目录不存在：{cfg.root}")
        return 2
    os.makedirs(cfg.out_dir, exist_ok=True)
    started_at = datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S")
    t_start = time.perf_counter()

    print(f"[QC] config    : {cfg.config_path or '(命令行参数)'}")
    print(f"[QC] root      : {cfg.root}")
    print(f"[QC] out       : {cfg.out_dir}")
    print(f"[QC] preprocess: {cfg.preprocess_dir}")
    print(f"[QC] nominal fs: {cfg.nominal_fs:g} Hz (DSP 使用实测采样率)")
    print(f"[QC] window    : {cfg.win_sec:g} s / hop {cfg.hop_sec:g} s")
    print(f"[QC] timestamp : {cfg.timestamp_unit}")

    records, missing_polar = discover_records(cfg)
    total_elapsed = time.perf_counter() - t_start
    print(f"[QC] records   : {len(records)}")
    if missing_polar:
        print(f"[QC] 缺少 Polar 金标: {', '.join(missing_polar)}")
    for r in records:
        s = r.summary
        print(f"  {r.folder:>4}  {s.get('conclusion', '—'):<4}  "
              f"总评={s.get('overall_score', 0):5.1f}  "
              f"完整={s.get('completeness_pct', 0):5.1f}%  "
              f"PPG={s.get('ppg_score', 0):5.1f}  ACC={s.get('acc_score', 0):5.1f}  "
              f"耗时={s.get('elapsed_s', 0):.2f}s")

    paths = write_outputs(records, cfg, missing_polar, started_at, total_elapsed)
    print("[QC] wrote:")
    for k, v in paths.items():
        if isinstance(v, list):
            print(f"  {k}: {len(v)} file(s)")
        else:
            print(f"  {k}: {v}")

    summary = _summary_frame(records)
    if len(summary):
        print("\n[QC] 结论统计:", summary["conclusion"].value_counts().to_dict())
        print("[QC] 分级统计:", summary["grade"].value_counts().to_dict())
    print(f"[QC] 总耗时  : {total_elapsed:.2f} 秒")
    if missing_polar:
        print("[QC] 缺少 Polar 金标:", ", ".join(missing_polar))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
