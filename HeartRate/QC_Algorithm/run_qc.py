# -*- coding: utf-8 -*-
"""
戒指 PPG 数据质量检查（硬件 + 信号质量）
=======================================================

输入目录结构（支持多受试者、多场景、Polar 可选）::

    <root>/
      P01/
        2026-11-20_静息/
          戒指/*.csv
          polar/*.CSV          # 可选
        2026-11-20_走路/
          戒指/*.csv
          polar/*.CSV
      P02/
        ...

输出：
    qc_out/qc_report.md
    qc_out/qc_summary.csv
    qc_out/qc_subject_summary.csv
    qc_out/qc_summary.json
    qc_out/qc_summary.xlsx
    qc_out/qc_plots/record_<受试者>__<场景>_overview.png
    qc_out/qc_plots/record_<受试者>__<场景>_spectrogram.png
    qc_out/qc_plots/dataset_summary.png
    qc_out/qc_plots/subject_<受试者>_summary.png
    qc_out/qc_windows/record_<受试者>__<场景>_windows.csv

用法::

    python -X utf8 run_qc.py --config qc_config.json
    python -X utf8 run_qc.py --root "E:\\...\\sample_data" --out "E:\\...\\qc_out"
    python -X utf8 run_qc.py --subject P01 --scene 静息
    python -X utf8 run_qc.py --no-plots
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from collections import OrderedDict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import qc_core as core

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# 默认阈值（可在 qc_config.json 的 hardware / signal 段覆盖）
# ---------------------------------------------------------------------------

DEFAULT_HARDWARE: Dict[str, float] = {
    "acc_full_scale_mg": 16000.0,
    "acc_range_warn_pct": 90.0,
    "acc_range_fail_pct": 99.0,
    "acc_plateau_warn_frac": 0.0005,
    "acc_plateau_fail_frac": 0.010,
    "max_saturation_frac": 0.010,
    "saturation_fail_frac": 0.050,
    "min_duration_s": 60.0,
    "min_duration_fail_s": 30.0,
    "max_packet_loss_frac": 0.010,
    "packet_loss_fail_frac": 0.050,
    "max_nan_frac": 0.001,
    "nan_fail_frac": 0.050,
    "fs_warn_frac": 0.020,
    "fs_fail_frac": 0.100,
    "max_freeze_s": 5.0,
    "freeze_fail_s": 30.0,
    "max_clock_jump_frac": 0.001,
    "max_clock_jump_fail_frac": 0.050,
    "max_reversed_frac": 0.001,
    "green_unique_min": 10,
    "acc_mag_mean_min_mg": 200.0,
    "acc_mag_mean_max_mg": 3000.0,
}

DEFAULT_TRIM: Dict[str, float] = {
    "start_s": 60.0,
    "end_s": 60.0,
}

DEFAULT_SIGNAL: Dict[str, float] = {
    "usable_pass_frac": 0.70,
    "usable_fail_frac": 0.25,
    "bad_window_pass_frac": 0.30,
    "bad_window_fail_frac": 0.75,
    "ppg_score_pass": 55.0,
    "ppg_score_fail": 30.0,
    "snr_pass": 4.0,
    "snr_fail": 2.0,
    "entropy_warn": 0.92,
    "acdc_min": 0.0002,
    "acdc_warn": 0.0010,
    "flat_frac_max": 0.10,
    "coh_warn": 0.80,
    "gait_warn": 0.60,
    "hr_observable_pass_frac": 0.50,
    "hr_observable_fail_frac": 0.10,
    "hr_ratio_warn": 0.10,
    "oracle_within5_warn": 20.0,
}

VERDICT_USABLE = "可用"
VERDICT_WATCH = "可用（需关注）"
VERDICT_UNUSABLE = "不可用"

STATUS_CN = {"PASS": "通过", "WARN": "关注", "FAIL": "失败", "N/A": "不适用"}
SCENE_CN = {"rest": "静息", "walk": "走路", "shake": "甩动", "mixed": "混合", "other": "其他"}
SCENE_ORDER = {"rest": 0, "walk": 1, "shake": 2, "mixed": 3, "other": 4}


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def safe_name(value: str) -> str:
    """把受试者/场景名变成安全的文件名。"""
    text = str(value)
    text = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", text)
    text = re.sub(r"\s+", "_", text.strip())
    text = text.strip("._")
    return text[:120] or "record"


def fnum(value: Any, default: Optional[float] = None) -> Optional[float]:
    return core.finite(value) if value is not None else default


def as_float(value: Any, default: float) -> float:
    v = core.finite(value)
    return float(v) if v is not None else float(default)


def fmt_num(value: Any, nd: int = 1, suffix: str = "") -> str:
    v = core.finite(value)
    if v is None:
        return "—"
    return f"{v:.{nd}f}{suffix}"


def fmt_pct(value: Any, nd: int = 1) -> str:
    v = core.finite(value)
    if v is None:
        return "—"
    return f"{v * 100.0:.{nd}f}%"


def md_escape(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


def md_table(headers: List[str], rows: List[List[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(md_escape(v) for v in row) + " |")
    return "\n".join(lines)


def classify_scene(name: str) -> str:
    text = str(name).lower()
    tags = []
    if any(k in text for k in ("静息", "休息", "rest", "sit", "seated")):
        tags.append("rest")
    if any(k in text for k in ("走", "walk", "jog", "run")):
        tags.append("walk")
    if any(k in text for k in ("摆", "甩", "摇", "shake", "wave", "swing")):
        tags.append("shake")
    if len(tags) > 1:
        return "mixed"
    return tags[0] if tags else "other"


def verdict_rank(verdict: str) -> int:
    if verdict == VERDICT_USABLE:
        return 0
    if verdict == VERDICT_WATCH:
        return 1
    return 2


def worst_verdict(records: List[core.Record]) -> Optional[str]:
    if not records:
        return None
    return max((r.summary.get("verdict", VERDICT_UNUSABLE) for r in records),
               key=verdict_rank)


def _looks_like_raw(path: str, cfg: core.QCConfig) -> bool:
    """检查 CSV 表头是否包含时间、PPG 和 ACC 列。"""
    try:
        with open(path, "r", encoding=cfg.encoding, errors="ignore") as f:
            header = f.readline().strip()
        cols = [c.strip().strip('"').lower() for c in header.split(cfg.delimiter)]
        required = [cfg.timestamp_column.lower(), cfg.ppg_channels[0].lower()]
        required += [c.lower() for c in cfg.acc_columns]
        return all(c in cols for c in required)
    except Exception:
        return False


def _list_csv(directory: str) -> List[str]:
    if not directory or not os.path.isdir(directory):
        return []
    files = []
    for name in os.listdir(directory):
        if name.startswith("."):
            continue
        if os.path.splitext(name)[1].lower() == ".csv":
            path = os.path.join(directory, name)
            if os.path.isfile(path):
                files.append(path)
    return sorted(files, key=core._natural_key)


def _list_csv_recursive(directory: str) -> List[str]:
    if not directory or not os.path.isdir(directory):
        return []
    files = []
    for dirpath, dirnames, filenames in os.walk(directory):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for name in filenames:
            if name.startswith("."):
                continue
            if os.path.splitext(name)[1].lower() == ".csv":
                path = os.path.join(dirpath, name)
                if os.path.isfile(path):
                    files.append(path)
    return sorted(files, key=core._natural_key)


def _find_subdir(parent: str, names: List[str]) -> Optional[str]:
    for name in names:
        path = os.path.join(parent, name)
        if os.path.isdir(path):
            return path
    return None


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

def load_config(config_path: Optional[str]) -> Tuple[core.QCConfig, Dict[str, float],
                                                      Dict[str, float], Dict[str, float],
                                                      Dict[str, Any]]:
    cfg = core.QCConfig()
    data: Dict[str, Any] = {}
    if config_path:
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"找不到配置文件：{config_path}")
        data = core.load_json_config(config_path)
        cfg.config_path = os.path.abspath(config_path)
        core.apply_config_file(cfg, data, os.path.dirname(cfg.config_path))

    hardware = dict(DEFAULT_HARDWARE)
    signal_cfg = dict(DEFAULT_SIGNAL)
    trim_cfg = dict(DEFAULT_TRIM)
    for key, value in (data.get("hardware") or {}).items():
        if key in hardware:
            v = core.finite(value)
            if v is not None:
                hardware[key] = float(v)
    for key, value in (data.get("signal") or {}).items():
        if key in signal_cfg:
            v = core.finite(value)
            if v is not None:
                signal_cfg[key] = float(v)
    for key, value in (data.get("trim") or {}).items():
        if key in trim_cfg:
            v = core.finite(value)
            if v is not None:
                trim_cfg[key] = float(v)
    return cfg, hardware, signal_cfg, trim_cfg, data


# ---------------------------------------------------------------------------
# 目录发现
# ---------------------------------------------------------------------------

def _is_ignored(path: str, name: str, cfg: core.QCConfig) -> bool:
    if name.startswith("."):
        return True
    for skip in (cfg.out_dir, cfg.preprocess_dir):
        if skip:
            try:
                if core._is_under(path, skip):
                    return True
            except Exception:
                pass
    return False


def _scene_has_data(path: str, cfg: core.QCConfig) -> bool:
    raw = _find_subdir(path, [cfg.raw_subdir, "戒指", "raw"])
    polar = _find_subdir(path, [cfg.polar_subdir, "polar", "Polar"])
    return bool(raw or polar)


def discover_inputs(root: str, cfg: core.QCConfig) -> List[Dict[str, Any]]:
    """
    返回 [{'subject':..., 'scene':..., 'dir':..., 'raw_file':...}, ...]。
    支持：
      root/P01/日期_场景/戒指
      root/P01/日期_场景/raw
      root/日期_场景/戒指          （没有受试者层时，受试者名用 root 目录名）
      root/P01/戒指                （一个受试者只有一个场景）
      root/P01/静息.csv            （扁平结构，一个 CSV 一个场景）
      root/静息.csv                （root 本身是扁平数据）
    """
    if not root or not os.path.isdir(root):
        return []

    items: List[Dict[str, Any]] = []

    def add_scene(subject: str, scene: str, sdir: str,
                  raw_file: Optional[str] = None) -> None:
        items.append(dict(subject=str(subject), scene=str(scene), dir=sdir,
                          raw_file=raw_file))

    def add_subject_dir(subject: str, sdir: str) -> None:
        """把一个受试者目录展开成若干场景。"""
        if _scene_has_data(sdir, cfg):
            add_scene(subject, subject, sdir)
            return

        found = False
        for sn in sorted(os.listdir(sdir), key=core._natural_key):
            sd = os.path.join(sdir, sn)
            if not os.path.isdir(sd) or _is_ignored(sd, sn, cfg):
                continue
            if _scene_has_data(sd, cfg):
                add_scene(subject, sn, sd)
                found = True

        # 兼容 运动数据1120 这种“受试者目录下直接放 静息.csv / 走路.csv /
        # 上下摆动.csv”的扁平结构。
        if not found:
            for path in _list_csv(sdir):
                if _looks_like_raw(path, cfg):
                    add_scene(subject,
                              os.path.splitext(os.path.basename(path))[0],
                              sdir, raw_file=path)

    root_name = os.path.basename(os.path.abspath(root)) or "ALL"

    # root 本身就是一条记录
    if _scene_has_data(root, cfg):
        add_scene(root_name, root_name, root)
        return items

    child_dirs = []
    for name in sorted(os.listdir(root), key=core._natural_key):
        sdir = os.path.join(root, name)
        if os.path.isdir(sdir) and not _is_ignored(sdir, name, cfg):
            child_dirs.append((name, sdir))

    scene_dirs = [(n, d) for n, d in child_dirs if _scene_has_data(d, cfg)]
    subject_dirs = [(n, d) for n, d in child_dirs if not _scene_has_data(d, cfg)]

    # 有受试者层：P01/P02/... 每个目录下再展开场景
    for name, sdir in subject_dirs:
        add_subject_dir(name, sdir)

    # 没有受试者层，或 root 下同时有场景和受试者目录：场景目录归到 root 名下
    if scene_dirs and not subject_dirs:
        for name, sdir in scene_dirs:
            add_scene(root_name, name, sdir)
    elif scene_dirs and subject_dirs:
        for name, sdir in scene_dirs:
            add_scene(root_name, name, sdir)

    # root 下直接放 CSV：一个 CSV 一个场景
    if not items:
        for path in _list_csv(root):
            if _looks_like_raw(path, cfg):
                add_scene(root_name,
                          os.path.splitext(os.path.basename(path))[0],
                          root, raw_file=path)
    return items


# ---------------------------------------------------------------------------
# 单条记录处理
# ---------------------------------------------------------------------------

def _polar_candidate_score(polar: core.PolarData, raw: Optional[core.RawData]) -> float:
    if polar is None or polar.start_epoch is None or raw is None:
        return 0.0
    try:
        p0 = float(polar.start_epoch + np.nanmin(polar.t))
        p1 = float(polar.start_epoch + np.nanmax(polar.t))
        ov = max(0.0, min(raw.t1, p1) - max(raw.t0, p0))
        return ov / max(1e-9, raw.duration_s)
    except Exception:
        return 0.0


def _select_polar(paths: List[str], raw: Optional[core.RawData],
                  cfg: core.QCConfig) -> Tuple[Optional[str], Optional[core.PolarData],
                                               List[Dict[str, Any]]]:
    """多个 Polar 文件时按与戒指记录的时间重叠率选一个。"""
    candidates: List[Tuple[float, str, Optional[core.PolarData], str]] = []
    for path in paths:
        try:
            pol = core.load_polar(path, cfg)
            candidates.append((_polar_candidate_score(pol, raw), path, pol, ""))
        except Exception as exc:
            candidates.append((-1.0, path, None, str(exc)))
    if not candidates:
        return None, None, []
    candidates.sort(key=lambda x: x[0], reverse=True)
    _, path, pol, err = candidates[0]
    notes = []
    if len(candidates) > 1:
        notes.append(dict(level="INFO", code="POLAR_MULTIPLE",
                          msg=f"该场景有 {len(candidates)} 个 Polar 文件，已按时间重叠率选择："
                              f"{os.path.basename(path)}"))
    if pol is None and err:
        notes.append(dict(level="WARN", code="POLAR_PARSE",
                          msg=f"Polar CSV 解析失败：{err}"))
    return path, pol, notes


def _trim_raw(rec: core.Record, cfg: core.QCConfig,
              trim_cfg: Dict[str, float]) -> None:
    """
    只保留中间一段做 QC。默认去掉前后各 60 s，对应“10 min 场景取中间 8 min”。
    短记录自动不裁剪，避免把数据裁没。
    """
    raw = rec.raw
    start = as_float(trim_cfg.get("start_s"), 60.0)
    end = as_float(trim_cfg.get("end_s"), 60.0)
    rec.trim_start_s = 0.0          # type: ignore[attr-defined]
    rec.trim_end_s = 0.0            # type: ignore[attr-defined]
    rec.trim_note = ""              # type: ignore[attr-defined]
    rec.original_duration_s = 0.0   # type: ignore[attr-defined]
    if raw is None:
        rec.trim_note = "无原始数据，未裁剪"  # type: ignore[attr-defined]
        return

    duration = float(raw.duration_s)
    rec.original_duration_s = duration  # type: ignore[attr-defined]
    if start <= 0 and end <= 0:
        rec.trim_note = "未启用裁剪"  # type: ignore[attr-defined]
        return
    if duration - start - end < 30.0:
        rec.trim_note = (f"原始仅 {duration:.1f}s，裁剪后不足 30s，"
                         f"本次未裁剪")  # type: ignore[attr-defined]
        return

    fs = float(raw.fs_measured)
    i0 = max(0, int(round(start * fs)))
    i1 = min(len(raw.green), len(raw.green) - int(round(end * fs)))
    if i1 - i0 < int(30.0 * fs):
        rec.trim_note = (f"原始仅 {duration:.1f}s，裁剪后不足 30s，"
                         f"本次未裁剪")  # type: ignore[attr-defined]
        return

    actual_start = i0 / max(1e-9, fs)
    actual_end = (len(raw.green) - i1) / max(1e-9, fs)

    raw.green = raw.green[i0:i1].copy()
    raw.acc = raw.acc[i0:i1].copy()
    raw.sample_t = raw.sample_t[i0:i1].copy()
    if raw.temp is not None:
        raw.temp = raw.temp[i0:i1].copy()

    # 同步裁剪 packet 序列，避免包级统计仍包含被裁掉的边缘
    if raw.packet_t is not None and len(raw.packet_t):
        t0 = float(raw.sample_t[0])
        t1 = float(raw.sample_t[-1])
        mask = ((raw.packet_t / 1000.0) >= (t0 - 1e-6)) & \
               ((raw.packet_t / 1000.0) <= (t1 + 1e-6))
        if np.any(mask):
            raw.packet_t = raw.packet_t[mask].copy()
            raw.packet_seq = raw.packet_seq[mask].copy()

    raw.n_rows = int(len(raw.green))
    raw.n_packets = int(len(raw.packet_seq)) if raw.packet_seq is not None else raw.n_packets
    raw.t0 = float(raw.sample_t[0])
    raw.t1 = float(raw.sample_t[-1])
    raw.duration_s = float(raw.t1 - raw.t0)

    green = raw.green.astype(np.float64)
    acc = raw.acc.astype(np.float64)
    valid_g = np.isfinite(green)
    g_valid = green[valid_g]
    ppg_nan_frac = float(np.mean(~valid_g)) if len(green) else 1.0
    acc_nan_frac = float(np.mean(~np.isfinite(acc))) if acc.size else 1.0

    if g_valid.size:
        saturation_frac = float(np.mean(g_valid >= g_valid.max() - 1e-9))
        green_min = float(np.min(g_valid))
        green_max = float(np.max(g_valid))
        green_mean = float(np.mean(g_valid))
        green_std = float(np.std(g_valid))
        green_unique = int(len(np.unique(g_valid)))
    else:
        saturation_frac = 1.0
        green_min = green_max = green_mean = green_std = 0.0
        green_unique = 0

    freeze_frac = 0.0
    freeze_max_s = 0.0
    if len(acc) > 1:
        d_acc = np.max(np.abs(np.diff(acc, axis=0)), axis=1)
        frozen = np.isfinite(d_acc) & (d_acc <= 1e-12)
        edges = np.diff(np.r_[0, frozen.astype(np.int8), 0])
        starts = np.where(edges == 1)[0]
        ends = np.where(edges == -1)[0]
        lengths = ends - starts
        if lengths.size:
            freeze_max_s = float(lengths.max()) / fs
            min_len = max(2, int(round(cfg.freeze_min_s * fs)))
            freeze_frac = float(lengths[lengths >= min_len].sum()) / max(1, len(d_acc))

    missing_packets = 0
    seq = np.asarray(raw.packet_seq, dtype=np.float64) if raw.packet_seq is not None else np.array([])
    for sd in np.diff(seq):
        if not np.isfinite(sd):
            continue
        sd_i = int(round(sd))
        if sd_i < -200:
            continue
        if sd_i > 1:
            missing_packets += sd_i - 1
    missing_packet_frac = missing_packets / max(1.0, float(len(seq) + missing_packets))

    stats = raw.stats
    stats.update(dict(
        n_rows=raw.n_rows,
        n_packets=raw.n_packets,
        span_s=raw.duration_s,
        t0_epoch=raw.t0,
        t1_epoch=raw.t1,
        t0_iso=core.iso(raw.t0),
        t1_iso=core.iso(raw.t1),
        ppg_nan_frac=ppg_nan_frac,
        acc_nan_frac=acc_nan_frac,
        saturation_frac=saturation_frac,
        freeze_frac=freeze_frac,
        freeze_max_s=freeze_max_s,
        green_min=green_min,
        green_max=green_max,
        green_mean=green_mean,
        green_std=green_std,
        green_unique=green_unique,
        acc_std_mg=[core.finite(np.nanstd(acc[:, i])) for i in range(3)],
        missing_packets=int(missing_packets),
        missing_packet_frac=core.finite(missing_packet_frac),
    ))
    if raw.temp is not None:
        temp = raw.temp.astype(np.float64)
        good_t = np.isfinite(temp)
        stats.update(dict(
            temp_nonnull=int(good_t.sum()),
            temp_min=core.finite(np.nanmin(temp)) if good_t.any() else None,
            temp_max=core.finite(np.nanmax(temp)) if good_t.any() else None,
            temp_mean=core.finite(np.nanmean(temp)) if good_t.any() else None,
            temp_std=core.finite(np.nanstd(temp)) if good_t.any() else None,
        ))

    rec.trim_start_s = actual_start  # type: ignore[attr-defined]
    rec.trim_end_s = actual_end      # type: ignore[attr-defined]
    rec.trim_note = (f"已去掉前 {actual_start:.0f}s、后 {actual_end:.0f}s，"
                     f"QC 使用中间 {raw.duration_s:.0f}s")  # type: ignore[attr-defined]


def process_record(item: Dict[str, Any], cfg: core.QCConfig,
                   hw_thr: Dict[str, float], sig_thr: Dict[str, float],
                   trim_cfg: Dict[str, float]) -> core.Record:
    subject = str(item["subject"])
    scene = str(item["scene"])
    sdir = str(item["dir"])
    folder = safe_name(f"{subject}__{scene}")

    rec = core.Record(folder=folder)
    rec.subject = subject                       # type: ignore[attr-defined]
    rec.scene = scene                           # type: ignore[attr-defined]
    rec.scene_type = classify_scene(scene)      # type: ignore[attr-defined]
    rec.display_name = f"{subject} / {scene}"   # type: ignore[attr-defined]

    # ---- 戒指原始文件 ----
    explicit_raw = item.get("raw_file")
    if explicit_raw:
        rec.raw_path = str(explicit_raw)
    else:
        raw_dir = _find_subdir(sdir, [cfg.raw_subdir, "戒指", "raw"])
        raw_files = _list_csv(raw_dir) if raw_dir else []
        if not raw_files:
            # 兼容直接放在场景目录下的 静息.csv / 走路.csv / 上下摆动.csv
            for path in _list_csv(sdir):
                if _looks_like_raw(path, cfg):
                    raw_files.append(path)
        if raw_files:
            raw_files = sorted(raw_files, key=core._natural_key)
            rec.raw_path = raw_files[0]
            if len(raw_files) > 1:
                rec.issues.append(core._issue(
                    "INFO", "RAW_MULTIPLE",
                    f"该场景有 {len(raw_files)} 个戒指 CSV，只使用第一个："
                    f"{os.path.basename(raw_files[0])}"))
        else:
            rec.issues.append(core._issue("FAIL", "RAW_MISSING", "缺少戒指原始数据"))

    # ---- Polar 文件（可选） ----
    polar_dir = _find_subdir(sdir, [cfg.polar_subdir, "polar", "Polar"])
    if polar_dir:
        polar_files = _list_csv_recursive(polar_dir) if cfg.polar_recursive else _list_csv(polar_dir)
    else:
        polar_files = []

    # ---- 读取 ----
    if rec.raw_path:
        try:
            rec.firmware_checks = core.firmware_precheck(rec.raw_path, cfg)
        except Exception as exc:
            rec.issues.append(core._issue("INFO", "FIRMWARE_CHECK_UNAVAILABLE", str(exc)))
        try:
            rec.raw = core.load_raw(rec.raw_path, cfg)
        except Exception as exc:
            rec.issues.append(core._issue("FAIL", "RAW_PARSE", f"原始 CSV 解析失败：{exc}"))

    if polar_files:
        rec.polar_path, rec.polar, polar_notes = _select_polar(polar_files, rec.raw, cfg)
        rec.issues.extend(polar_notes)
        if rec.polar is None and not any(i.get("code") == "POLAR_PARSE" for i in rec.issues):
            rec.issues.append(core._issue("WARN", "POLAR_PARSE", "Polar 文件不可用"))

    if rec.raw is not None and rec.polar is not None and rec.polar.start_epoch is not None:
        t_raw = core.raw_time_from_filename(rec.raw_path or "")
        if t_raw is not None:
            rec.pair_offset_s = float(t_raw) - float(rec.polar.start_epoch)

    if rec.raw is not None:
        _trim_raw(rec, cfg, trim_cfg)

    if rec.raw is not None:
        try:
            rec.windows = core.window_metrics(rec.raw, rec.polar, cfg)
        except Exception as exc:
            rec.issues.append(core._issue("FAIL", "WINDOW_METRICS",
                                          f"窗口 QC 计算失败：{exc}"))
            rec.windows = pd.DataFrame()

    # ---- 原 QC 核心：文件级检查 ----
    try:
        core.check_record(rec, cfg)
    except Exception as exc:
        rec.issues.append(core._issue("FAIL", "CHECK_RECORD",
                                      f"文件级 QC 计算失败：{exc}"))
        rec.status = "FAIL"
        rec.tier = "C"
        rec.summary = dict(folder=folder, status="FAIL", tier="C",
                           n_fail=1, n_warn=0, n_issues=1,
                           issues=f"[FAIL:CHECK_RECORD] {exc}")

    # ---- 新的硬件状态 + 信号质量状态 ----
    hw = assess_hardware(rec, cfg, hw_thr)
    sig = assess_signal(rec, cfg, sig_thr)
    apply_assessment(rec, hw, sig)
    return rec


# ---------------------------------------------------------------------------
# 硬件状态
# ---------------------------------------------------------------------------

def assess_hardware(rec: core.Record, cfg: core.QCConfig,
                    thr: Dict[str, float]) -> Dict[str, Any]:
    reasons: List[str] = []
    warnings: List[str] = []
    score = 100.0
    raw = rec.raw
    s = rec.summary or {}
    details: Dict[str, Any] = {}

    if raw is None:
        return dict(status="FAIL", score=0.0,
                    reasons=["缺少可解析的戒指原始数据"],
                    warnings=[], details=details)

    def reason(msg: str, penalty: float) -> None:
        nonlocal score
        reasons.append(msg)
        score -= penalty

    def warn(msg: str, penalty: float) -> None:
        nonlocal score
        warnings.append(msg)
        score -= penalty

    # 采样率
    fs = fnum(raw.fs_measured)
    fs_ratio = (fs / cfg.nominal_fs) if (fs is not None and cfg.nominal_fs > 0) else None
    details["fs_measured"] = fs
    details["fs_ratio"] = fs_ratio
    if fs_ratio is None:
        reason("无法估计实测采样率", 40.0)
    else:
        fs_dev = abs(fs_ratio - 1.0)
        if fs_dev > thr["fs_fail_frac"]:
            reason(f"实测采样率 {fs:.2f} Hz 与标称 {cfg.nominal_fs:g} Hz 偏差 "
                   f"{fs_dev*100:.1f}%", 40.0)
        elif fs_dev > thr["fs_warn_frac"]:
            warn(f"实测采样率 {fs:.2f} Hz 与标称 {cfg.nominal_fs:g} Hz 偏差 "
                 f"{fs_dev*100:.1f}%", 12.0)

    # 时长
    duration = fnum(raw.duration_s)
    details["duration_s"] = duration
    if duration is None:
        reason("无法计算记录时长", 40.0)
    elif duration < thr["min_duration_fail_s"]:
        reason(f"记录时长 {duration:.1f}s 小于 {thr['min_duration_fail_s']:g}s", 45.0)
    elif duration < thr["min_duration_s"]:
        warn(f"记录时长 {duration:.1f}s 小于建议值 {thr['min_duration_s']:g}s", 12.0)

    # 丢包
    loss = fnum(s.get("missing_packet_frac"))
    details["missing_packet_frac"] = loss
    if loss is not None:
        if loss > thr["packet_loss_fail_frac"]:
            reason(f"预计丢包 {loss*100:.2f}% 超过 {thr['packet_loss_fail_frac']*100:g}%", 35.0)
        elif loss > thr["max_packet_loss_frac"]:
            warn(f"预计丢包 {loss*100:.3f}% 超过 {thr['max_packet_loss_frac']*100:g}%", 12.0)

    # 时间戳
    n_rows = max(1, int(raw.n_rows))
    n_pkt = max(1, int(raw.n_packets))
    time_bad = int(raw.stats.get("time_bad_rows", 0) or 0)
    ts_neg = int(raw.stats.get("n_ts_negative", 0) or 0)
    ts_large = int(raw.stats.get("n_ts_large", 0) or 0)
    details.update(time_bad_rows=time_bad, n_ts_negative=ts_neg, n_ts_large=ts_large)
    if time_bad / n_rows > 0.01:
        reason(f"{time_bad}/{n_rows} 个时间戳不是数值", 25.0)
    elif time_bad:
        warn(f"{time_bad}/{n_rows} 个时间戳不是数值，已插值", 5.0)
    if ts_neg / n_pkt > thr["max_reversed_frac"] * 10:
        reason(f"{ts_neg} 个数据包时间戳出现负步进", 30.0)
    elif ts_neg:
        warn(f"{ts_neg} 个数据包时间戳出现负步进", 6.0)
    if ts_large / n_pkt > thr["max_clock_jump_fail_frac"]:
        reason(f"{ts_large} 个时间戳步长异常（时钟跳变）", 25.0)
    elif ts_large / n_pkt > thr["max_clock_jump_frac"]:
        warn(f"{ts_large} 个时间戳步长异常（时钟跳变）", 8.0)

    # NaN
    ppg_nan = fnum(s.get("ppg_nan_frac"), 0.0) or 0.0
    acc_nan = fnum(s.get("acc_nan_frac"), 0.0) or 0.0
    details.update(ppg_nan_frac=ppg_nan, acc_nan_frac=acc_nan)
    if ppg_nan > thr["nan_fail_frac"]:
        reason(f"PPG 缺失 {ppg_nan*100:.1f}%", 35.0)
    elif ppg_nan > thr["max_nan_frac"]:
        warn(f"PPG 缺失 {ppg_nan*100:.2f}%", 8.0)
    if acc_nan > thr["nan_fail_frac"]:
        reason(f"ACC 缺失 {acc_nan*100:.1f}%", 35.0)
    elif acc_nan > thr["max_nan_frac"]:
        warn(f"ACC 缺失 {acc_nan*100:.2f}%", 8.0)

    # PPG 饱和 / 分辨率
    sat = fnum(s.get("saturation_frac"), 0.0) or 0.0
    green_unique = int(raw.stats.get("green_unique", 0) or 0)
    green_std = fnum(raw.stats.get("green_std"), 0.0) or 0.0
    details.update(saturation_frac=sat, green_unique=green_unique, green_std=green_std)
    if sat > thr["saturation_fail_frac"]:
        reason(f"PPG 饱和样本 {sat*100:.1f}%", 30.0)
    elif sat > thr["max_saturation_frac"]:
        warn(f"PPG 饱和样本 {sat*100:.2f}%", 8.0)
    if green_unique < thr["green_unique_min"]:
        reason(f"PPG 只有 {green_unique} 个不同取值，分辨率过低", 40.0)
    if green_std <= 0:
        reason("PPG 信号为常数（无变化）", 45.0)

    # ACC 冻结
    freeze_max = fnum(s.get("freeze_max_s"), 0.0) or 0.0
    details.update(freeze_max_s=freeze_max, freeze_frac=fnum(s.get("freeze_frac"), 0.0))
    if freeze_max >= thr["freeze_fail_s"]:
        reason(f"ACC 冻结 {freeze_max:.1f}s，设备可能卡死", 50.0)
    elif freeze_max >= thr["max_freeze_s"]:
        warn(f"ACC 冻结 {freeze_max:.1f}s", 12.0)

    # ACC 量程 / 饱和平台
    acc = raw.acc
    full_scale = thr["acc_full_scale_mg"]
    try:
        abs_acc = np.abs(acc.astype(np.float64))
        acc_max_abs = float(np.nanmax(abs_acc))
        acc_axis_max = [float(np.nanmax(abs_acc[:, i])) for i in range(3)]
        acc_mag = np.linalg.norm(acc.astype(np.float64), axis=1)
        acc_mag_mean = float(np.nanmean(acc_mag))
        acc_mag_max = float(np.nanmax(acc_mag))
        plateau_thr = max(1.0, acc_max_abs * 0.995)
        acc_plateau_frac = float(np.mean(np.any(abs_acc >= plateau_thr, axis=1)))
        acc_range_pct = 100.0 * acc_max_abs / max(1e-9, full_scale)
    except Exception:
        acc_max_abs = acc_axis_max = None
        acc_mag_mean = acc_mag_max = acc_plateau_frac = acc_range_pct = 0.0
    details.update(acc_max_abs_mg=acc_max_abs, acc_axis_max_mg=acc_axis_max,
                   acc_mag_max_mg=acc_mag_max, acc_mag_mean_mg=acc_mag_mean,
                   acc_range_pct=acc_range_pct,
                   acc_plateau_frac=acc_plateau_frac, acc_full_scale_mg=full_scale)

    if acc_range_pct >= thr["acc_range_fail_pct"]:
        warn(f"ACC 峰值 {acc_max_abs:.0f} mg 达到配置量程的 {acc_range_pct:.0f}%"
             f"（满量程 {full_scale:g} mg），可能削顶", 15.0)
    elif acc_range_pct >= thr["acc_range_warn_pct"]:
        warn(f"ACC 峰值 {acc_max_abs:.0f} mg 达到配置量程的 {acc_range_pct:.0f}%", 8.0)
    if acc_plateau_frac >= thr["acc_plateau_fail_frac"]:
        warn(f"ACC 峰值平台占比 {acc_plateau_frac*100:.2f}%，疑似饱和/削顶；"
             f"请确认戒指 ACC 量程", 15.0)
    elif acc_plateau_frac >= thr["acc_plateau_warn_frac"]:
        warn(f"ACC 峰值平台占比 {acc_plateau_frac*100:.2f}%，接近量程", 8.0)
    if acc_mag_mean is not None and not (thr["acc_mag_mean_min_mg"] <= acc_mag_mean
                                         <= thr["acc_mag_mean_max_mg"]):
        warn(f"ACC 模长均值 {acc_mag_mean:.0f} mg 偏离 1 g 较大（可能未佩戴或量程配置错误）",
             6.0)

    # 固件预检（只作为定位信息，不直接判失败）
    fw_rows = 0
    try:
        for item in rec.firmware_checks or []:
            for span in item.get("rows", []) or []:
                fw_rows += max(0, int(span[1]) - int(span[0]) + 1)
    except Exception:
        fw_rows = 0
    details["firmware_out_of_range_rows"] = fw_rows
    if fw_rows > 0:
        warnings.append(f"固件预检发现 {fw_rows} 行超出默认导出范围（仅用于定位，"
                        f"不直接判失败）")

    score = float(np.clip(score, 0.0, 100.0))
    if reasons:
        status = "FAIL"
    elif warnings or score < 90.0:
        status = "WARN"
    else:
        status = "PASS"

    details["status"] = status
    details["score"] = score
    return dict(status=status, score=score, reasons=reasons,
                warnings=warnings, details=details)


# ---------------------------------------------------------------------------
# 信号质量状态
# ---------------------------------------------------------------------------

def assess_signal(rec: core.Record, cfg: core.QCConfig,
                  thr: Dict[str, float]) -> Dict[str, Any]:
    reasons: List[str] = []
    warnings: List[str] = []
    notes: List[str] = []
    score = 100.0
    s = rec.summary or {}
    w = rec.windows
    details: Dict[str, Any] = {}

    def reason(msg: str, penalty: float) -> None:
        nonlocal score
        reasons.append(msg)
        score -= penalty

    def warn(msg: str, penalty: float) -> None:
        nonlocal score
        warnings.append(msg)
        score -= penalty

    if w is None or w.empty:
        return dict(status="FAIL", score=0.0,
                    reasons=["无法计算窗口指标（记录过短或信号不可用）"],
                    warnings=[], notes=[], details=details)

    # 原 QC 核心把“ACC 能量过低”也算作窗口不可用，这对静息/坐姿不公平：
    # 静息时 ACC 本来就接近 0。这里重新计算“PPG 自身是否可用”，ACC 能量只作为
    # 运动强度/运动伪影的辅助信息。
    if all(c in w.columns for c in ("flag_dc", "flag_flat", "flag_spec_flat")):
        ppg_bad = ((w["flag_dc"].astype(int) == 1)
                   | (w["flag_flat"].astype(int) == 1)
                   | (w["flag_spec_flat"].astype(int) == 1))
        s["core_usable_frac"] = s.get("usable_frac")
        s["core_bad_window_frac"] = s.get("bad_window_frac")
        s["usable_frac"] = float((~ppg_bad).mean())
        s["bad_window_frac"] = float(ppg_bad.mean())
        if "flag_acc_high" in w.columns:
            s["motion_high_frac"] = float(w["flag_acc_high"].mean())
        if "flag_acc_low" in w.columns:
            s["acc_low_frac"] = float(w["flag_acc_low"].mean())

    usable = fnum(s.get("usable_frac"))
    bad = fnum(s.get("bad_window_frac"))
    ppg = fnum(s.get("ppg_score"))
    snr = fnum(s.get("ppg_peak_snr_median"))
    entropy = fnum(s.get("spectral_entropy_median"))
    acdc = fnum(s.get("acdc_median"))
    flat = fnum(s.get("flat_frac_median"))
    coh = fnum(s.get("coh_max_median"))
    gait = fnum(s.get("gait_match_frac"))
    hr_obs = fnum(s.get("hr_observable_frac"))
    hr_ratio = fnum(s.get("hr_ratio_median"))
    oracle5 = fnum(s.get("oracle_within5_pct"))
    details.update(usable_frac=usable, bad_window_frac=bad, ppg_score=ppg,
                   ppg_peak_snr_median=snr, spectral_entropy_median=entropy,
                   acdc_median=acdc, flat_frac_median=flat,
                   coh_max_median=coh, gait_match_frac=gait,
                   hr_observable_frac=hr_obs, hr_ratio_median=hr_ratio,
                   oracle_within5_pct=oracle5, n_windows=int(len(w)))

    if usable is not None:
        if usable < thr["usable_fail_frac"]:
            reason(f"可用窗口仅 {usable*100:.0f}%", 35.0)
        elif usable < thr["usable_pass_frac"]:
            warn(f"可用窗口 {usable*100:.0f}%，低于 {thr['usable_pass_frac']*100:.0f}%", 12.0)
    if bad is not None:
        if bad > thr["bad_window_fail_frac"]:
            reason(f"坏窗口比例 {bad*100:.0f}%", 30.0)
        elif bad > thr["bad_window_pass_frac"]:
            warn(f"坏窗口比例 {bad*100:.0f}%", 10.0)
    if ppg is not None:
        if ppg < thr["ppg_score_fail"]:
            reason(f"PPG 质量得分 {ppg:.0f}", 25.0)
        elif ppg < thr["ppg_score_pass"]:
            warn(f"PPG 质量得分 {ppg:.0f}，低于 {thr['ppg_score_pass']:.0f}", 10.0)
    if snr is not None:
        if snr < thr["snr_fail"]:
            reason(f"PPG 峰值信噪比 {snr:.1f}", 20.0)
        elif snr < thr["snr_pass"]:
            warn(f"PPG 峰值信噪比 {snr:.1f}，低于 {thr['snr_pass']:.1f}", 8.0)
    if entropy is not None and entropy >= thr["entropy_warn"]:
        warn(f"频谱熵 {entropy:.3f}（频谱偏平，HR 峰弱）", 8.0)
    if acdc is not None and acdc < thr["acdc_min"]:
        warn(f"AC/DC 中位数 {acdc:.5f} 过低（低灌注/接触差）", 8.0)
    elif acdc is not None and acdc < thr["acdc_warn"]:
        warn(f"AC/DC 中位数 {acdc:.5f} 偏低（低幅信号，建议降权）", 4.0)
    if flat is not None and flat > thr["flat_frac_max"]:
        warn(f"平坦线比例 {flat*100:.0f}%", 8.0)

    # 静息/坐姿时 ACC 能量很低，PPG-ACC 相干性容易因两路都很小而虚高；
    # 只有 ACC 能量确实达到运动水平时，才把相干/步态匹配当作运动伪影告警。
    acc_std_med = fnum(s.get("acc_std_mg_median"), 0.0) or 0.0
    motion_high = fnum(s.get("motion_high_frac"), 0.0) or 0.0
    motion_present = (acc_std_med >= cfg.acc_std_min_mg) or (motion_high >= 0.10)
    details["motion_present"] = int(motion_present)
    if motion_present and coh is not None and coh >= thr["coh_warn"]:
        warn(f"PPG-ACC 最大相干性 {coh:.2f}（运动伪影明显）", 8.0)
    if motion_present and gait is not None and gait >= thr["gait_warn"]:
        warn(f"步态匹配窗口 {gait*100:.0f}%", 8.0)

    if rec.polar is not None:
        if hr_obs is not None:
            if hr_obs < thr["hr_observable_fail_frac"]:
                reason(f"HR 可观测窗口仅 {hr_obs*100:.0f}%", 25.0)
            elif hr_obs < thr["hr_observable_pass_frac"]:
                warn(f"HR 可观测窗口 {hr_obs*100:.0f}%", 10.0)
        if hr_ratio is not None and hr_ratio < thr["hr_ratio_warn"]:
            warn(f"HR 频带/主峰功率比 {hr_ratio:.2f}", 8.0)
        if oracle5 is not None and oracle5 < thr["oracle_within5_warn"]:
            warn(f"最优 PPG 峰落在 Polar HR ±5 bpm 内的窗口仅 {oracle5:.0f}%", 6.0)
    else:
        notes.append("缺少 Polar 金标：未评估 HR 误差、HR 可观测性和金标准覆盖率；"
                     "本次结论仅基于戒指自身信号质量")

    # 评分（与阈值判定独立，仅用于排序/汇总）
    if usable is not None:
        score -= max(0.0, thr["usable_pass_frac"] - usable) * 60.0
    if bad is not None:
        score -= max(0.0, bad - thr["bad_window_pass_frac"]) * 50.0
    if ppg is not None:
        score -= max(0.0, thr["ppg_score_pass"] - ppg) * 0.30
    if snr is not None:
        score -= max(0.0, thr["snr_pass"] - snr) / max(1e-9, thr["snr_pass"]) * 15.0
    if entropy is not None:
        score -= max(0.0, entropy - thr["entropy_warn"]) * 120.0
    if acdc is not None and acdc < thr["acdc_min"]:
        score -= (thr["acdc_min"] - acdc) / max(1e-9, thr["acdc_min"]) * 8.0
    elif acdc is not None and acdc < thr["acdc_warn"]:
        score -= (thr["acdc_warn"] - acdc) / max(1e-9, thr["acdc_warn"]) * 4.0
    if flat is not None:
        score -= max(0.0, flat - thr["flat_frac_max"]) * 40.0
    if motion_present and coh is not None:
        score -= max(0.0, coh - thr["coh_warn"]) * 30.0
    if motion_present and gait is not None:
        score -= max(0.0, gait - thr["gait_warn"]) * 20.0
    if rec.polar is not None:
        if hr_obs is not None:
            score -= max(0.0, thr["hr_observable_pass_frac"] - hr_obs) * 40.0
        if hr_ratio is not None:
            score -= max(0.0, thr["hr_ratio_warn"] - hr_ratio) * 30.0
        if oracle5 is not None:
            score -= max(0.0, thr["oracle_within5_warn"] - oracle5) * 0.20
    score = float(np.clip(score, 0.0, 100.0))

    if reasons:
        status = "FAIL"
    elif warnings or score < 85.0:
        status = "WARN"
    else:
        status = "PASS"

    if status == "FAIL":
        grade = "不足"
    elif status == "WARN":
        grade = "需关注"
    elif score >= 85.0:
        grade = "优秀"
    elif score >= 70.0:
        grade = "良好"
    else:
        grade = "需关注"

    details.update(status=status, score=score, grade=grade)
    return dict(status=status, score=score, grade=grade, reasons=reasons,
                warnings=warnings, notes=notes, details=details)


# ---------------------------------------------------------------------------
# 综合判定
# ---------------------------------------------------------------------------

def _sample_tag_and_weight(s: Dict[str, Any], verdict: str) -> Tuple[str, float]:
    """把信号细节映射成训练用标签和权重。"""
    if verdict == VERDICT_UNUSABLE:
        return "不可用", 0.0

    acdc = fnum(s.get("acdc_median"))
    ppg = fnum(s.get("ppg_score"))
    coh = fnum(s.get("coh_max_median"))
    gait = fnum(s.get("gait_match_frac"))
    hr_obs = fnum(s.get("hr_observable_frac"))
    hr_ratio = fnum(s.get("hr_ratio_median"))
    motion_present = bool(s.get("motion_present"))

    tags: List[str] = []
    if (acdc is not None and acdc < 0.0010) or (ppg is not None and ppg < 55.0):
        tags.append("低幅")
    if motion_present and ((coh is not None and coh >= 0.80)
                           or (gait is not None and gait >= 0.60)):
        tags.append("运动伪影")
    if ((hr_obs is not None and hr_obs < 0.50)
            or (hr_ratio is not None and hr_ratio < 0.10)):
        tags.append("HR弱可观测")

    if not tags:
        return ("其他需关注", 0.80) if verdict == VERDICT_WATCH else ("优质", 1.0)

    tag = "+".join(tags)
    weights = {
        "低幅": 0.65,
        "运动伪影": 0.75,
        "HR弱可观测": 0.75,
        "低幅+运动伪影": 0.50,
        "低幅+HR弱可观测": 0.50,
        "运动伪影+HR弱可观测": 0.55,
        "低幅+运动伪影+HR弱可观测": 0.40,
    }
    return tag, float(weights.get(tag, 0.60))


def apply_assessment(rec: core.Record, hw: Dict[str, Any], sig: Dict[str, Any]) -> None:
    s = rec.summary = dict(rec.summary or {})
    hw_status = hw["status"]
    sig_status = sig["status"]

    scene_type = getattr(rec, "scene_type", "other")
    if hw_status == "FAIL":
        verdict = VERDICT_UNUSABLE
        origin = "硬件"
    elif sig_status == "FAIL" and scene_type == "shake" and hw_status != "FAIL":
        # 甩动段本身就不适合做 HR，信号差是预期现象；它只用于检查 ACC 量程。
        verdict = VERDICT_WATCH
        origin = "甩动段信号"
    elif sig_status == "FAIL":
        verdict = VERDICT_UNUSABLE
        origin = "信号质量"
    elif hw_status == "WARN" or sig_status == "WARN":
        verdict = VERDICT_WATCH
        origin = "关注"
    else:
        verdict = VERDICT_USABLE
        origin = "无"

    qc_score = 0.45 * hw["score"] + 0.55 * sig["score"]
    qc_score = float(np.clip(qc_score, 0.0, 100.0))
    if verdict == VERDICT_UNUSABLE:
        grade = "不可用"
    elif verdict == VERDICT_WATCH:
        grade = "需关注"
    elif qc_score >= 85.0:
        grade = "优秀"
    else:
        grade = "良好"

    if verdict == VERDICT_UNUSABLE:
        if origin == "硬件":
            action = "更换戒指或检查硬件后补采"
        elif scene_type == "shake":
            action = "确认 ACC 量程/佩戴后减幅复测"
        else:
            action = "检查佩戴松紧/防滑后复测；仍差则更换戒指补采"
    elif verdict == VERDICT_WATCH:
        if origin == "甩动段信号":
            action = "可用；甩动段信号差/ACC 接近量程，确认量程或减幅复测"
        elif sig_status == "WARN":
            action = "可用；建议复测（关注信号质量告警）"
        elif hw_status == "WARN":
            action = "可用；关注硬件告警（确认量程/丢包/时钟）"
        else:
            action = "可用；建议复测"
    else:
        action = "可直接使用"

    if verdict == VERDICT_USABLE:
        training_use = "可直接用于训练"
    elif verdict == VERDICT_WATCH:
        training_use = "可用于训练（困难/需关注样本，建议降权）"
    else:
        training_use = "不建议用于训练（需补采/换戒指）"

    s.update(dict(
        subject=getattr(rec, "subject", ""),
        scene=getattr(rec, "scene", ""),
        scene_type=scene_type,
        scene_type_cn=SCENE_CN.get(scene_type, scene_type),
        record_folder=rec.folder,
        display_name=getattr(rec, "display_name", rec.folder),
        hardware_status=hw_status,
        hardware_score=hw["score"],
        hardware_reasons="；".join(dict.fromkeys(hw["reasons"])),
        hardware_warnings="；".join(dict.fromkeys(hw["warnings"])),
        signal_status=sig_status,
        signal_score=sig["score"],
        signal_grade=sig.get("grade", ""),
        signal_reasons="；".join(dict.fromkeys(sig["reasons"])),
        signal_warnings="；".join(dict.fromkeys(sig["warnings"])),
        signal_notes="；".join(dict.fromkeys(sig.get("notes", []))),
        verdict=verdict,
        verdict_origin=origin,
        action=action,
        training_use=training_use,
        qc_score=qc_score,
        usable_for_hr=int(verdict != VERDICT_UNUSABLE),
        polar_status=("有 Polar" if rec.polar is not None
                      else ("Polar 解析失败" if rec.polar_path else "缺少 Polar")),
        original_duration_s=getattr(rec, "original_duration_s", None),
        trim_start_s=getattr(rec, "trim_start_s", 0.0),
        trim_end_s=getattr(rec, "trim_end_s", 0.0),
        trim_note=getattr(rec, "trim_note", ""),
    ))

    for key, value in hw.get("details", {}).items():
        s[key] = value
    for key, value in sig.get("details", {}).items():
        s[key] = value

    sample_tag, sample_weight = _sample_tag_and_weight(s, verdict)
    s["sample_tag"] = sample_tag
    s["sample_weight"] = sample_weight

    # 保留旧 QC 核心的文件级状态供排查，但最终 file_status 使用新判定。
    s["core_file_status"] = s.get("status", rec.status)
    rec.status = ("FAIL" if verdict == VERDICT_UNUSABLE
                  else ("WARN" if verdict == VERDICT_WATCH else "PASS"))
    s["status"] = rec.status
    s["file_status"] = rec.status
    s["conclusion"] = verdict
    s["grade"] = grade
    s["file_usable"] = int(verdict != VERDICT_UNUSABLE)

    all_reasons = list(hw["reasons"]) + list(sig["reasons"])
    all_warnings = (list(hw["warnings"]) + list(sig["warnings"])
                    + list(sig.get("notes", [])))
    s["reasons"] = "；".join(dict.fromkeys(all_reasons))
    s["warnings"] = "；".join(dict.fromkeys(all_warnings))
    s["n_issues"] = len(rec.issues)
    s["n_fail"] = int(sum(1 for i in rec.issues if i.get("level") == "FAIL"))
    s["n_warn"] = int(sum(1 for i in rec.issues if i.get("level") == "WARN"))
    s["issues"] = " | ".join(f"[{i.get('level')}:{i.get('code')}] {i.get('msg')}"
                             for i in rec.issues)


# ---------------------------------------------------------------------------
# 受试者汇总
# ---------------------------------------------------------------------------

def build_subject_summary(records: List[core.Record]) -> List[Dict[str, Any]]:
    groups: "OrderedDict[str, List[core.Record]]" = OrderedDict()
    for rec in records:
        groups.setdefault(getattr(rec, "subject", "ALL"), []).append(rec)

    rows: List[Dict[str, Any]] = []
    for subject, recs in groups.items():
        recs = sorted(recs, key=lambda r: (SCENE_ORDER.get(getattr(r, "scene_type", "other"), 9),
                                           core._natural_key(getattr(r, "scene", r.folder))))
        n_usable = sum(1 for r in recs if r.summary.get("verdict") == VERDICT_USABLE)
        n_watch = sum(1 for r in recs if r.summary.get("verdict") == VERDICT_WATCH)
        n_unusable = sum(1 for r in recs if r.summary.get("verdict") == VERDICT_UNUSABLE)
        missing_polar = [getattr(r, "scene", r.folder) for r in recs
                         if r.polar is None]

        by_type: Dict[str, List[core.Record]] = {}
        for r in recs:
            by_type.setdefault(getattr(r, "scene_type", "other"), []).append(r)

        rest = by_type.get("rest", [])
        walk = by_type.get("walk", [])
        shake = by_type.get("shake", [])

        def type_verdict(items: List[core.Record]) -> str:
            if not items:
                return "—"
            w = worst_verdict(items)
            return w or "—"

        def type_action(items: List[core.Record]) -> str:
            if not items:
                return ""
            acts = []
            for r in items:
                if r.summary.get("verdict") == VERDICT_UNUSABLE:
                    acts.append(r.summary.get("action", "复测"))
                elif r.summary.get("verdict") == VERDICT_WATCH:
                    acts.append("复测/关注")
            return "、".join(dict.fromkeys(acts))

        hr_scenes = rest + walk
        if hr_scenes:
            unusable_hr = [r for r in hr_scenes
                           if r.summary.get("verdict") == VERDICT_UNUSABLE]
            warn_hr = [r for r in hr_scenes
                       if r.summary.get("verdict") == VERDICT_WATCH]
        else:
            unusable_hr, warn_hr = [], []

        if unusable_hr:
            subject_verdict = "不可用 / 需补采"
            recommendation = "换戒指或重新佩戴补采（静息/走路）"
        elif any(r.summary.get("verdict") == VERDICT_UNUSABLE for r in shake):
            subject_verdict = "可用（ACC 异常）"
            recommendation = "可用；确认 ACC 量程或减幅复测"
        elif warn_hr:
            subject_verdict = "可用（需关注）"
            recommendation = "可用；运动困难样本建议训练降权，必要时复测"
        elif any(r.summary.get("verdict") == VERDICT_WATCH for r in shake):
            subject_verdict = "可用（需关注 ACC）"
            recommendation = "可用；确认 ACC 量程"
        elif hr_scenes:
            subject_verdict = "可用"
            recommendation = "可直接使用"
        else:
            subject_verdict = "待定"
            recommendation = "缺少静息/走路场景，建议补采"

        if hr_scenes:
            usable_for_hr = "是" if not unusable_hr else "否"
        else:
            usable_for_hr = "待定"

        rows.append(dict(
            subject=subject,
            n_scenes=len(recs),
            n_usable=n_usable,
            n_watch=n_watch,
            n_unusable=n_unusable,
            n_missing_polar=len(missing_polar),
            missing_polar_scenes="、".join(missing_polar),
            rest_verdict=type_verdict(rest),
            walk_verdict=type_verdict(walk),
            shake_verdict=type_verdict(shake),
            rest_action=type_action(rest),
            walk_action=type_action(walk),
            shake_action=type_action(shake),
            subject_verdict=subject_verdict,
            usable_for_hr=usable_for_hr,
            recommendation=recommendation,
            mean_qc_score=float(np.nanmean([as_float(r.summary.get("qc_score"), np.nan)
                                             for r in recs])),
            mean_hardware_score=float(np.nanmean([as_float(r.summary.get("hardware_score"), np.nan)
                                                   for r in recs])),
            mean_signal_score=float(np.nanmean([as_float(r.summary.get("signal_score"), np.nan)
                                                 for r in recs])),
            scenes="、".join(getattr(r, "scene", r.folder) for r in recs),
        ))
    return rows


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------

def _short_label(rec: core.Record, max_len: int = 14) -> str:
    text = f"{getattr(rec, 'subject', '')}\n{getattr(rec, 'scene', rec.folder)}"
    if len(text) > max_len + 1:
        text = text[:max_len] + "…"
    return text


def plot_dataset_summary(records: List[core.Record],
                         subject_rows: List[Dict[str, Any]], out_path: str) -> None:
    if not records:
        return
    plt.close("all")
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))

    # 1) 每个受试者的可用/关注/不可用场景数
    ax = axes[0, 0]
    subs = [r["subject"] for r in subject_rows]
    usable = np.array([r["n_usable"] for r in subject_rows], dtype=float)
    watch = np.array([r["n_watch"] for r in subject_rows], dtype=float)
    unusable = np.array([r["n_unusable"] for r in subject_rows], dtype=float)
    x = np.arange(len(subs))
    ax.bar(x, usable, color="#2ca02c", label="可用")
    ax.bar(x, watch, bottom=usable, color="#ff7f0e", label="可用（需关注）")
    ax.bar(x, unusable, bottom=usable + watch, color="#d62728", label="不可用")
    ax.set_xticks(x)
    ax.set_xticklabels(subs, rotation=30, ha="right")
    ax.set_ylabel("场景数")
    ax.set_title("受试者级场景结论")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")

    # 2) 每条记录的硬件/信号得分
    ax = axes[0, 1]
    labels = [_short_label(r) for r in records]
    x = np.arange(len(records))
    hw_scores = [as_float(r.summary.get("hardware_score"), np.nan) for r in records]
    sig_scores = [as_float(r.summary.get("signal_score"), np.nan) for r in records]
    ax.bar(x - 0.2, hw_scores, width=0.4, color="#1f77b4", label="硬件得分")
    ax.bar(x + 0.2, sig_scores, width=0.4, color="#9467bd", label="信号得分")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0, 105)
    ax.axhline(60, color="gray", ls="--", lw=0.8)
    ax.set_ylabel("得分")
    ax.set_title("每条记录的硬件/信号质量得分")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")

    # 3) 硬件 vs 信号散点
    ax = axes[1, 0]
    colors = {VERDICT_USABLE: "#2ca02c", VERDICT_WATCH: "#ff7f0e",
              VERDICT_UNUSABLE: "#d62728"}
    for verdict in (VERDICT_USABLE, VERDICT_WATCH, VERDICT_UNUSABLE):
        sub = [r for r in records if r.summary.get("verdict") == verdict]
        if not sub:
            continue
        ax.scatter([as_float(r.summary.get("hardware_score"), np.nan) for r in sub],
                   [as_float(r.summary.get("signal_score"), np.nan) for r in sub],
                   s=60, alpha=0.85, c=colors[verdict], label=verdict,
                   edgecolors="white", linewidths=0.5)
    ax.axvline(60, color="gray", ls="--", lw=0.8)
    ax.axhline(60, color="gray", ls="--", lw=0.8)
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 105)
    ax.set_xlabel("硬件得分")
    ax.set_ylabel("信号得分")
    ax.set_title("硬件 vs 信号（左下角需优先处理）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # 4) 可用窗口/坏窗口比例
    ax = axes[1, 1]
    usable_frac = np.array([as_float(r.summary.get("usable_frac"), np.nan) * 100
                            for r in records], dtype=float)
    bad_frac = np.array([as_float(r.summary.get("bad_window_frac"), np.nan) * 100
                         for r in records], dtype=float)
    x = np.arange(len(records))
    ax.bar(x - 0.2, usable_frac, width=0.4, color="#2ca02c", label="可用窗口 %")
    ax.bar(x + 0.2, bad_frac, width=0.4, color="#d62728", label="坏窗口 %")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0, 105)
    ax.axhline(80, color="#2ca02c", ls="--", lw=0.8)
    ax.axhline(25, color="#d62728", ls="--", lw=0.8)
    ax.set_ylabel("窗口比例 (%)")
    ax.set_title("可用窗口 vs 坏窗口")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")

    fig.suptitle(f"戒指 QC 数据集汇总（{len(records)} 条记录，"
                 f"{len(subject_rows)} 位受试者）", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_subject_summary(subject: str, records: List[core.Record], out_path: str) -> None:
    if not records:
        return
    plt.close("all")
    recs = sorted(records, key=lambda r: (SCENE_ORDER.get(getattr(r, "scene_type", "other"), 9),
                                          core._natural_key(getattr(r, "scene", r.folder))))
    labels = [getattr(r, "scene", r.folder) for r in recs]
    x = np.arange(len(recs))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    hw = [as_float(r.summary.get("hardware_score"), np.nan) for r in recs]
    sig = [as_float(r.summary.get("signal_score"), np.nan) for r in recs]
    ax.bar(x - 0.2, hw, width=0.4, color="#1f77b4", label="硬件得分")
    ax.bar(x + 0.2, sig, width=0.4, color="#9467bd", label="信号得分")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("得分")
    ax.set_title(f"{subject} - 场景得分")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    usable = [as_float(r.summary.get("usable_frac"), np.nan) * 100 for r in recs]
    bad = [as_float(r.summary.get("bad_window_frac"), np.nan) * 100 for r in recs]
    ax.bar(x - 0.2, usable, width=0.4, color="#2ca02c", label="可用窗口 %")
    ax.bar(x + 0.2, bad, width=0.4, color="#d62728", label="坏窗口 %")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("窗口比例 (%)")
    ax.set_title(f"{subject} - 窗口可用性")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------

RECORD_FIRST_COLUMNS = [
    "subject", "scene", "scene_type_cn", "verdict", "action", "training_use",
    "sample_tag", "sample_weight", "qc_score", "hardware_status", "hardware_score", "signal_status",
    "signal_score", "signal_grade", "file_status", "core_file_status",
    "polar_status", "original_duration_s",
    "trim_start_s", "trim_end_s", "raw_duration_s", "trim_note", "fs_measured",
    "usable_frac", "bad_window_frac", "ppg_score", "hr_observable_frac",
    "ppg_peak_snr_median", "spectral_entropy_median", "acdc_median",
    "coh_max_median", "gait_match_frac", "acc_max_abs_mg", "acc_mag_max_mg",
    "acc_range_pct", "acc_plateau_frac", "hardware_reasons", "hardware_warnings",
    "signal_reasons", "signal_warnings", "signal_notes", "reasons", "warnings",
    "raw_file", "polar_file", "record_folder",
]


def records_frame(records: List[core.Record]) -> pd.DataFrame:
    rows = [dict(r.summary or {}) for r in records]
    df = pd.DataFrame(rows)
    for col in RECORD_FIRST_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    rest = [c for c in df.columns if c not in RECORD_FIRST_COLUMNS]
    return df[RECORD_FIRST_COLUMNS + rest]


def write_json_report(path: str, records: List[core.Record],
                      subject_rows: List[Dict[str, Any]], cfg: core.QCConfig,
                      missing_polar: List[str], started_at: str,
                      elapsed_s: float, plot_paths: List[str]) -> Dict[str, Any]:
    verdict_counts: Dict[str, int] = {}
    hw_counts: Dict[str, int] = {}
    sig_counts: Dict[str, int] = {}
    for r in records:
        v = str(r.summary.get("verdict", ""))
        verdict_counts[v] = verdict_counts.get(v, 0) + 1
        hs = str(r.summary.get("hardware_status", ""))
        hw_counts[hs] = hw_counts.get(hs, 0) + 1
        ss = str(r.summary.get("signal_status", ""))
        sig_counts[ss] = sig_counts.get(ss, 0) + 1

    report: Dict[str, Any] = {
        "generated_at": datetime.now(core.TZ).strftime("%Y-%m-%d %H:%M:%S %z"),
        "started_at": started_at,
        "total_elapsed_s": core.finite(elapsed_s),
        "config_path": cfg.config_path,
        "paths": {
            "input_root": cfg.root,
            "raw_subdir": cfg.raw_subdir,
            "polar_subdir": cfg.polar_subdir,
            "output_dir": cfg.out_dir,
            "plots_dir": os.path.join(cfg.out_dir, "qc_plots"),
            "windows_dir": os.path.join(cfg.out_dir, "qc_windows"),
        },
        "config": core.to_py(core.asdict(cfg)),
        "overall": {
            "n_subjects": len(subject_rows),
            "n_records": len(records),
            "verdict_counts": verdict_counts,
            "hardware_status_counts": hw_counts,
            "signal_status_counts": sig_counts,
            "n_usable": sum(1 for r in records
                            if r.summary.get("verdict") == VERDICT_USABLE),
            "n_watch": sum(1 for r in records
                           if r.summary.get("verdict") == VERDICT_WATCH),
            "n_unusable": sum(1 for r in records
                              if r.summary.get("verdict") == VERDICT_UNUSABLE),
            "n_missing_polar": len(missing_polar),
            "missing_polar_records": missing_polar,
            "n_with_polar": sum(1 for r in records if r.polar is not None),
            "plot_files": plot_paths,
        },
        "subjects": subject_rows,
        "records": [],
    }
    for r in records:
        entry = {
            "subject": getattr(r, "subject", ""),
            "scene": getattr(r, "scene", ""),
            "scene_type": getattr(r, "scene_type", ""),
            "folder": r.folder,
            "raw_path": r.raw_path,
            "polar_path": r.polar_path,
            "polar_used": int(r.polar is not None),
            "status": r.status,
            "verdict": r.summary.get("verdict"),
            "action": r.summary.get("action"),
            "hardware": {
                "status": r.summary.get("hardware_status"),
                "score": r.summary.get("hardware_score"),
                "reasons": r.summary.get("hardware_reasons"),
                "warnings": r.summary.get("hardware_warnings"),
            },
            "signal": {
                "status": r.summary.get("signal_status"),
                "score": r.summary.get("signal_score"),
                "grade": r.summary.get("signal_grade"),
                "reasons": r.summary.get("signal_reasons"),
                "warnings": r.summary.get("signal_warnings"),
                "notes": r.summary.get("signal_notes"),
            },
            "summary": core.to_py(r.summary),
            "issues": core.to_py(r.issues),
        }
        if r.raw is not None:
            entry["raw_stats"] = core.to_py(r.raw.stats)
        if r.polar is not None:
            entry["polar_stats"] = core.to_py(r.polar.stats)
        report["records"].append(entry)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(core.to_py(report), f, ensure_ascii=False, indent=2)
    return report


def write_markdown_report(path: str, report: Dict[str, Any],
                          records: List[core.Record],
                          subject_rows: List[Dict[str, Any]],
                          missing_polar: List[str]) -> None:
    o = report["overall"]
    lines: List[str] = []
    add = lines.append

    add("# 戒指 PPG 数据质量报告（硬件 + 信号质量）")
    add("")
    add(f"- 生成时间：{report['generated_at']}")
    add(f"- 输入根目录：`{report['paths']['input_root']}`")
    add(f"- 输出目录：`{report['paths']['output_dir']}`")
    add(f"- 受试者数：**{o['n_subjects']}**")
    add(f"- 场景记录数：**{o['n_records']}**")
    add(f"- 结论：可用 **{o['n_usable']}**，可用（需关注）**{o['n_watch']}**，"
        f"不可用 **{o['n_unusable']}**")
    add(f"- 缺少 Polar：**{o['n_missing_polar']}** 条（不影响戒指数据评估，"
        f"仅 HR 金标准相关指标留空）")
    trim_starts = [as_float(r.summary.get("trim_start_s"), 0.0) for r in records]
    trim_ends = [as_float(r.summary.get("trim_end_s"), 0.0) for r in records]
    qc_durs = [as_float(r.summary.get("raw_duration_s"), 0.0) for r in records]
    if trim_starts:
        s0, s1 = min(trim_starts), max(trim_starts)
        e0, e1 = min(trim_ends), max(trim_ends)
        d0, d1 = min(qc_durs), max(qc_durs)
        if abs(s0 - s1) < 0.5 and abs(e0 - e1) < 0.5:
            add(f"- QC 区间：去掉前后各约 {s0:.0f} s；"
                f"QC 使用中间 {d0:.0f}–{d1:.0f} s")
        else:
            add(f"- QC 区间：去掉前 {s0:.0f}–{s1:.0f} s、后 {e0:.0f}–{e1:.0f} s；"
                f"QC 使用中间 {d0:.0f}–{d1:.0f} s")
    add("")
    add("**具体记录：**")
    add("")

    def _rec_label(rec: core.Record) -> str:
        return f"{getattr(rec, 'subject', '')} / {getattr(rec, 'scene', rec.folder)}"

    unusable_recs = [r for r in records
                     if r.summary.get("verdict") == VERDICT_UNUSABLE]
    watch_recs = [r for r in records
                  if r.summary.get("verdict") == VERDICT_WATCH]
    usable_recs = [r for r in records
                   if r.summary.get("verdict") == VERDICT_USABLE]

    if unusable_recs:
        items = []
        for r in unusable_recs:
            act = r.summary.get("action", "")
            items.append(f"`{_rec_label(r)}`" + (f"（{act}）" if act else ""))
        add(f"- **不可用（需补采/换戒指）**：" + "；".join(items))
    else:
        add("- **不可用（需补采/换戒指）**：无")
    if watch_recs:
        add("- **可用（需关注）**：" + "、".join(f"`{_rec_label(r)}`"
                                                for r in watch_recs))
    else:
        add("- **可用（需关注）**：无")
    if usable_recs:
        add("- **可用**：" + "、".join(f"`{_rec_label(r)}`"
                                       for r in usable_recs))
    else:
        add("- **可用**：无")

    n_direct = sum(1 for r in records
                   if r.summary.get("training_use") == "可直接用于训练")
    n_hard = sum(1 for r in records
                 if str(r.summary.get("training_use", "")).startswith("可用于训练"))
    n_no = sum(1 for r in records
               if str(r.summary.get("training_use", "")).startswith("不建议"))
    add(f"- **训练用途**：可直接训练 **{n_direct}** 条；"
        f"困难/需关注样本 **{n_hard}** 条（建议降权）；"
        f"不建议训练 **{n_no}** 条")
    tag_counts: Dict[str, int] = {}
    for r in records:
        tag = str(r.summary.get("sample_tag", ""))
        tag_counts[tag] = tag_counts.get(tag, 0) + 1
    if tag_counts:
        add("- **样本标签**：" + "；".join(
            f"{k} {v}" for k, v in sorted(tag_counts.items(),
                                           key=lambda kv: (-kv[1], kv[0]))))
    add("")
    add("> 判定口径：`硬件状态` 只回答“戒指/导出/时间戳/ACC/PPG 原始数据是否正常”；"
        "`信号质量` 回答“PPG 波形是否足以做 HR 分析”。两者分开，避免把佩戴/运动"
        "伪影误判成硬件损坏。")
    add("")

    # 1. 受试者结论
    add("## 1. 受试者级结论")
    add("")
    if subject_rows:
        rows = []
        for r in subject_rows:
            rows.append([
                r["subject"], r["n_scenes"], r["n_usable"], r["n_watch"],
                r["n_unusable"], r["n_missing_polar"],
                r["rest_verdict"], r["walk_verdict"], r["shake_verdict"],
                r["subject_verdict"], r["recommendation"],
            ])
        add(md_table(["受试者", "场景", "可用", "需关注", "不可用", "缺Polar",
                      "静息", "走路", "甩动", "结论", "建议"], rows))
    else:
        add("未发现可处理的数据。")
    add("")

    # 2. 场景明细
    add("## 2. 场景级明细")
    add("")
    rows = []
    for rec in records:
        s = rec.summary
        rows.append([
            getattr(rec, "subject", ""), getattr(rec, "scene", rec.folder),
            s.get("scene_type_cn", ""),
            fmt_num(s.get("raw_duration_s"), 0),
            fmt_num(s.get("fs_measured"), 2),
            STATUS_CN.get(str(s.get("hardware_status")), s.get("hardware_status")),
            STATUS_CN.get(str(s.get("signal_status")), s.get("signal_status")),
            s.get("verdict", ""), s.get("training_use", ""),
            fmt_num(s.get("qc_score"), 1),
            fmt_num(s.get("hardware_score"), 1), fmt_num(s.get("signal_score"), 1),
            fmt_pct(s.get("usable_frac"), 0), fmt_num(s.get("ppg_score"), 0),
            fmt_num(s.get("ppg_peak_snr_median"), 1),
            s.get("polar_status", ""), s.get("action", ""),
        ])
    add(md_table(["受试者", "场景", "类型", "QC时长s", "fsHz", "硬件", "信号",
                  "结论", "训练用途", "总分", "硬件分", "信号分", "可用窗口", "PPG分",
                  "SNR", "Polar", "建议"], rows))
    add("")

    # 2.1 样本标签与训练权重
    add("### 2.1 样本标签与训练权重")
    add("")
    tag_rows = []
    for rec in records:
        s = rec.summary
        tag_rows.append([
            getattr(rec, "subject", ""), getattr(rec, "scene", rec.folder),
            s.get("sample_tag", ""), fmt_num(s.get("sample_weight"), 2),
            s.get("training_use", ""),
        ])
    add(md_table(["受试者", "场景", "样本标签", "权重", "训练用途"], tag_rows))
    add("")
    add("- `低幅`：AC/DC 偏低或 PPG 质量得分偏低；")
    add("- `运动伪影`：PPG-ACC 相干性高或步态匹配窗口多；")
    add("- `HR弱可观测`：有 Polar 时 HR 可观测窗口 <50%，或 HR 频带/主峰功率比 <0.10；")
    add("- 多个标签用 `+` 连接；训练时可直接用 `sample_weight` 做加权 L1/MSE。")
    add("")

    # 3. 硬件检查
    add("## 3. 硬件层面检查")
    add("")
    rows = []
    for rec in records:
        s = rec.summary
        rows.append([
            f"{getattr(rec, 'subject', '')} / {getattr(rec, 'scene', rec.folder)}",
            fmt_num(s.get("fs_measured"), 2),
            fmt_num(s.get("raw_duration_s"), 0),
            fmt_pct(s.get("missing_packet_frac"), 3),
            fmt_num(s.get("time_bad_rows"), 0),
            fmt_num(s.get("n_ts_negative"), 0),
            fmt_num(s.get("n_ts_large"), 0),
            fmt_pct(s.get("ppg_nan_frac"), 2),
            fmt_pct(s.get("acc_nan_frac"), 2),
            fmt_pct(s.get("saturation_frac"), 2),
            fmt_num(s.get("freeze_max_s"), 1),
            fmt_num(s.get("acc_max_abs_mg"), 0),
            fmt_num(s.get("acc_mag_max_mg"), 0),
            fmt_num(s.get("acc_range_pct"), 1),
            fmt_pct(s.get("acc_plateau_frac"), 2),
            STATUS_CN.get(str(s.get("hardware_status")), s.get("hardware_status")),
            fmt_num(s.get("hardware_score"), 0),
        ])
    add(md_table(["受试者 / 场景", "fsHz", "QC时长s", "丢包%", "时间戳坏行",
                  "负步进", "大跳变", "PPG NaN%", "ACC NaN%", "PPG饱和%",
                  "冻结s", "ACC峰值mg", "模长maxmg", "量程%", "平台%", "硬件", "得分"], rows))
    add("")
    add(f"- `ACC 量程%` 按配置的满量程 `{report['config'].get('hardware', {}).get('acc_full_scale_mg', 16000)} mg` 计算；"
        f"如果实际硬件是 ±8 g，请在 `qc_config.json` 中把 `hardware.acc_full_scale_mg` 改成 `8000`。")
    add("- `ACC峰值mg` 是单轴最大绝对值；`模长maxmg` 是三轴合成模长，可能比单轴大约 √3 倍。")
    add("- `平台%` 表示三轴中任意一轴接近本次记录峰值的样本比例，用来发现“削顶”平台；"
        "该指标不依赖满量程配置。")
    add("- 固件预检只用于定位越界行，不直接判硬件失败。")
    add("")

    # 4. 信号质量
    add("## 4. 信号质量检查")
    add("")
    rows = []
    for rec in records:
        s = rec.summary
        rows.append([
            f"{getattr(rec, 'subject', '')} / {getattr(rec, 'scene', rec.folder)}",
            fmt_pct(s.get("usable_frac"), 0),
            fmt_pct(s.get("bad_window_frac"), 0),
            fmt_num(s.get("ppg_score"), 0),
            fmt_num(s.get("ppg_peak_snr_median"), 1),
            fmt_num(s.get("spectral_entropy_median"), 3),
            fmt_num(s.get("acdc_median"), 5),
            fmt_num(s.get("flat_frac_median"), 3),
            fmt_num(s.get("coh_max_median"), 2),
            fmt_pct(s.get("gait_match_frac"), 0),
            fmt_pct(s.get("hr_observable_frac"), 0),
            fmt_num(s.get("hr_ratio_median"), 2),
            fmt_num(s.get("oracle_within5_pct"), 0, "%"),
            s.get("signal_grade", ""),
            STATUS_CN.get(str(s.get("signal_status")), s.get("signal_status")),
            fmt_num(s.get("signal_score"), 0),
        ])
    add(md_table(["受试者 / 场景", "可用窗口", "坏窗口", "PPG分", "SNR",
                  "频谱熵", "AC/DC", "平坦线", "PPG-ACC相干", "步态%",
                  "HR可观测", "HR功率比", "±5bpm", "等级", "信号", "得分"], rows))
    add("")
    add("- `可用窗口` / `坏窗口` 按 PPG 自身判定（AC/DC、平坦线、频谱熵）；"
        "静息时 ACC 能量低不再算坏窗口，ACC 能量改用于判断运动强度。")
    add("- 没有 Polar 时，`HR可观测`、`HR功率比`、`±5bpm` 留空是正常的；"
        "此时只看戒指自身信号质量。")
    add("")

    # 5. 缺失 Polar
    add("## 5. 缺少 Polar 金标的记录")
    add("")
    if missing_polar:
        for item in missing_polar:
            add(f"- `{item}`")
        add("")
        add("这些记录已正常完成戒指数据评估；建议补导 Polar 后再比较 HR 误差。")
    else:
        add("所有记录都有可用 Polar。")
    add("")

    # 6. 需要关注 / 复测的记录
    add("## 6. 告警与复测建议")
    add("")
    any_issue = False
    for rec in records:
        s = rec.summary
        if (s.get("hardware_status") == "PASS" and s.get("signal_status") == "PASS"
                and s.get("file_status") == "PASS" and rec.polar is not None):
            continue
        any_issue = True
        add(f"### {getattr(rec, 'subject', '')} / {getattr(rec, 'scene', rec.folder)}")
        add("")
        add(f"- 结论：**{s.get('verdict', '')}**（硬件 {STATUS_CN.get(str(s.get('hardware_status')), s.get('hardware_status'))}，"
            f"信号 {STATUS_CN.get(str(s.get('signal_status')), s.get('signal_status'))}）")
        add(f"- 训练用途：{s.get('training_use', '')}")
        add(f"- 建议：{s.get('action', '')}")
        if s.get("hardware_reasons"):
            add(f"- 硬件失败项：{s.get('hardware_reasons')}")
        if s.get("hardware_warnings"):
            add(f"- 硬件告警：{s.get('hardware_warnings')}")
        if s.get("signal_reasons"):
            add(f"- 信号失败项：{s.get('signal_reasons')}")
        if s.get("signal_warnings"):
            add(f"- 信号告警：{s.get('signal_warnings')}")
        if s.get("signal_notes"):
            add(f"- 说明：{s.get('signal_notes')}")
        add("")
    if not any_issue:
        add("所有记录硬件和信号质量均通过；有 Polar 的记录也通过金标准检查。")
        add("")

    # 7. 受试者行动清单
    add("## 7. 受试者行动清单")
    add("")
    for r in subject_rows:
        add(f"### {r['subject']}")
        add("")
        add(f"- 静息：{r['rest_verdict']}"
            + (f"（{r['rest_action']}）" if r["rest_action"] else ""))
        add(f"- 走路：{r['walk_verdict']}"
            + (f"（{r['walk_action']}）" if r["walk_action"] else ""))
        add(f"- 甩动：{r['shake_verdict']}"
            + (f"（{r['shake_action']}）" if r["shake_action"] else ""))
        add(f"- 可用于 HR 分析：**{r['usable_for_hr']}**")
        add(f"- 结论：**{r['subject_verdict']}**")
        add(f"- 建议：{r['recommendation']}")
        if r["missing_polar_scenes"]:
            add(f"- 缺少 Polar：{r['missing_polar_scenes']}")
        add("")

    # 8. 输出文件
    add("## 8. 输出文件")
    add("")
    add("```text")
    add("qc_report.md                 本报告")
    add("qc_summary.csv               每条记录一行")
    add("qc_subject_summary.csv       每个受试者一行")
    add("qc_summary.json              结构化结果")
    add("qc_summary.xlsx              Excel 多工作表（openpyxl 或 xlsxwriter）")
    add("qc_windows/                  每条记录的逐窗口 QC 指标")
    add("qc_plots/                    8 面板 overview、spectrogram、数据集/受试者汇总图")
    add("```")
    add("")
    add("## 9. 判读标准（默认值）")
    add("")
    add("| 项目 | 通过 | 关注 | 失败 |")
    add("|---|---|---|---|")
    add("| 可用窗口比例 | ≥70% | 25%–70% | <25% |")
    add("| 坏窗口比例 | ≤30% | 30%–75% | >75% |")
    add("| PPG 质量得分 | ≥55 | 30–55 | <30 |")
    add("| 峰值 SNR | ≥4 | 2–4 | <2 |")
    add("| 频谱熵 | <0.92 | ≥0.92 | — |")
    add("| AC/DC | ≥0.001 | 0.0002–0.001 | <0.0002 |")
    add("| HR 可观测（有 Polar） | ≥50% | 10%–50% | <10% |")
    add("| 丢包 | ≤1% | 1%–5% | >5% |")
    add("| 采样率偏差 | ≤2% | 2%–10% | >10% |")
    add("| 记录时长 | ≥60s | 30–60s | <30s |")
    add("| ACC 冻结 | <5s | 5–30s | ≥30s |")
    add("| PPG 饱和 | ≤1% | 1%–5% | >5% |")
    add("")
    add("> 阈值均在 `qc_config.json` 的 `hardware` / `signal` 段中可调。"
        "换硬件、换佩戴方式或换人群后建议重新校准。")
    add("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(
        description="戒指 PPG 硬件 + 信号质量 QC（支持多受试者、多场景、Polar 可选）")
    ap.add_argument("--config", default=os.path.join(script_dir, "qc_config.json"),
                    help="JSON 配置文件；默认使用脚本同目录 qc_config.json")
    ap.add_argument("--root", default=None, help="数据根目录（覆盖配置）")
    ap.add_argument("--out", default=None, help="输出目录（覆盖配置）")
    ap.add_argument("--subject", default=None, help="只处理名称包含该字符串的受试者")
    ap.add_argument("--scene", default=None, help="只处理名称包含该字符串的场景")
    ap.add_argument("--max-records", type=int, default=None, help="最多处理多少条场景记录")
    ap.add_argument("--no-plots", action="store_true", help="跳过 PNG 图表生成")
    ap.add_argument("--no-preprocess", action="store_true",
                    help="不写出 preprocess_data 预处理副本")
    args = ap.parse_args(argv)

    started_at = datetime.now(core.TZ).strftime("%Y-%m-%d %H:%M:%S %z")
    t_start = time.perf_counter()

    cfg, hw_thr, sig_thr, trim_cfg, raw_cfg = load_config(args.config or None)
    if args.root:
        cfg.root = os.path.abspath(args.root)
    if args.out:
        cfg.out_dir = os.path.abspath(args.out)
    if args.no_plots:
        cfg.make_plots = False
    if args.no_preprocess:
        cfg.write_preprocessed_data = False

    if not cfg.root or not os.path.isdir(cfg.root):
        ap.error(f"输入根目录不存在：{cfg.root}")
    if not cfg.out_dir:
        cfg.out_dir = os.path.join(script_dir, "qc_out")
    cfg.out_dir = os.path.abspath(cfg.out_dir)
    os.makedirs(cfg.out_dir, exist_ok=True)
    plot_dir = os.path.join(cfg.out_dir, "qc_plots")
    win_dir = os.path.join(cfg.out_dir, "qc_windows")
    os.makedirs(win_dir, exist_ok=True)
    if cfg.make_plots:
        os.makedirs(plot_dir, exist_ok=True)

    print(f"[QC] config : {cfg.config_path or '(none)'}")
    print(f"[QC] root   : {cfg.root}")
    print(f"[QC] out    : {cfg.out_dir}")
    print(f"[QC] fs     : {cfg.nominal_fs:g} Hz nominal; window {cfg.win_sec:g}s / hop {cfg.hop_sec:g}s")

    items = discover_inputs(cfg.root, cfg)
    if args.subject:
        items = [it for it in items if args.subject in str(it["subject"])]
    if args.scene:
        items = [it for it in items if args.scene in str(it["scene"])]
    if args.max_records:
        items = items[:int(args.max_records)]

    if not items:
        print("[QC] 未发现符合结构的数据：")
        print("     root/<受试者>/<日期_场景>/戒指/*.csv  (+ polar/*.CSV)")
        return 1

    print(f"[QC] records: {len(items)}")
    records: List[core.Record] = []
    missing_polar: List[str] = []
    for idx, item in enumerate(items, start=1):
        rec = process_record(item, cfg, hw_thr, sig_thr, trim_cfg)
        records.append(rec)
        if rec.polar is None:
            missing_polar.append(f"{getattr(rec, 'subject', '')} / "
                                 f"{getattr(rec, 'scene', rec.folder)}")
        s = rec.summary
        print(f"  [{idx:>2}/{len(items)}] {getattr(rec, 'subject', ''):<8s} "
              f"{getattr(rec, 'scene', rec.folder):<20s} "
              f"硬件={STATUS_CN.get(str(s.get('hardware_status')), '?'):<4s} "
              f"信号={STATUS_CN.get(str(s.get('signal_status')), '?'):<4s} "
              f"结论={s.get('verdict', '?'):<10s} "
              f"总分={fmt_num(s.get('qc_score'), 1)}")

    # 逐窗口指标
    for rec in records:
        if rec.windows is not None and not rec.windows.empty:
            path = os.path.join(win_dir, f"record_{rec.folder}_windows.csv")
            rec.windows.to_csv(path, index=False, encoding="utf-8-sig")

    # 图表
    plot_paths: List[str] = []
    if cfg.make_plots:
        for rec in records:
            try:
                plot_paths.extend(core.plot_record(rec, cfg, plot_dir))
            except Exception as exc:
                rec.issues.append(core._issue("INFO", "PLOT_FAILED", f"绘图失败：{exc}"))
        try:
            dataset_png = os.path.join(plot_dir, "dataset_summary.png")
            plot_dataset_summary(records, build_subject_summary(records), dataset_png)
            if os.path.exists(dataset_png):
                plot_paths.append(dataset_png)
        except Exception as exc:
            print(f"[QC] 数据集汇总图生成失败：{exc}")
        for subject in OrderedDict.fromkeys(getattr(r, "subject", "ALL") for r in records):
            sub = [r for r in records if getattr(r, "subject", "ALL") == subject]
            try:
                path = os.path.join(plot_dir, f"subject_{safe_name(subject)}_summary.png")
                plot_subject_summary(str(subject), sub, path)
                if os.path.exists(path):
                    plot_paths.append(path)
            except Exception as exc:
                print(f"[QC] 受试者 {subject} 汇总图生成失败：{exc}")

    # 表格和报告
    subject_rows = build_subject_summary(records)
    df = records_frame(records)
    summary_csv = os.path.join(cfg.out_dir, "qc_summary.csv")
    df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    subject_df = pd.DataFrame(subject_rows)
    subject_csv = os.path.join(cfg.out_dir, "qc_subject_summary.csv")
    subject_df.to_csv(subject_csv, index=False, encoding="utf-8-sig")

    elapsed = time.perf_counter() - t_start
    json_path = os.path.join(cfg.out_dir, "qc_summary.json")
    report = write_json_report(json_path, records, subject_rows, cfg,
                               missing_polar, started_at, elapsed, plot_paths)

    md_path = os.path.join(cfg.out_dir, "qc_report.md")
    write_markdown_report(md_path, report, records, subject_rows, missing_polar)

    xlsx_path = os.path.join(cfg.out_dir, "qc_summary.xlsx")
    excel_engine = ("openpyxl" if importlib.util.find_spec("openpyxl")
                    else ("xlsxwriter" if importlib.util.find_spec("xlsxwriter") else ""))
    try:
        if not excel_engine:
            raise RuntimeError("未安装 openpyxl 或 xlsxwriter")
        with pd.ExcelWriter(xlsx_path, engine=excel_engine) as writer:
            df.to_excel(writer, sheet_name="records", index=False)
            subject_df.to_excel(writer, sheet_name="subjects", index=False)
            hw_cols = [c for c in ["subject", "scene", "hardware_status", "hardware_score",
                                   "raw_duration_s", "fs_measured", "missing_packet_frac",
                                   "saturation_frac", "freeze_max_s", "acc_max_abs_mg",
                                   "acc_mag_max_mg", "acc_range_pct", "acc_plateau_frac",
                                   "hardware_reasons", "hardware_warnings"] if c in df.columns]
            df[hw_cols].to_excel(writer, sheet_name="hardware", index=False)
            sig_cols = [c for c in ["subject", "scene", "signal_status", "signal_score",
                                    "signal_grade", "usable_frac", "bad_window_frac",
                                    "ppg_score", "ppg_peak_snr_median",
                                    "spectral_entropy_median", "acdc_median",
                                    "coh_max_median", "gait_match_frac",
                                    "hr_observable_frac", "hr_ratio_median",
                                    "signal_reasons", "signal_warnings",
                                    "signal_notes"] if c in df.columns]
            df[sig_cols].to_excel(writer, sheet_name="signal", index=False)
    except Exception as exc:
        print(f"[QC] Excel 写出失败（可忽略）：{exc}")
        xlsx_path = ""

    print("[QC] wrote:")
    print(f"  summary_csv : {summary_csv}")
    print(f"  subject_csv : {subject_csv}")
    print(f"  summary_json: {json_path}")
    print(f"  report_md   : {md_path}")
    if xlsx_path:
        print(f"  summary_xlsx: {xlsx_path}")
    if cfg.make_plots:
        print(f"  plots       : {plot_dir} ({len(plot_paths)} file(s))")
    print(f"[QC] 结论统计: {report['overall']['verdict_counts']}")
    print(f"[QC] 总耗时  : {elapsed:.2f} 秒")
    return 0


if __name__ == "__main__":
    sys.exit(main())
