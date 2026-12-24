#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone V3: subject-aware QC and calibration support.

No raw files are changed. Signal review rules never reject wear-training data.
The local .qc_runtime directory is optional, for this workspace's bundled Python.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent / '.qc_runtime'))
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import skew

# Feature definitions retained from the verified implementation.
PPG = ["green1", "red1", "ir1", "green2", "red2", "ir2"]

CHANNEL_VOTE_DEFAULTS = [
    {'metric': 'acf', 'direction': 'max'},
    {'metric': 'band_power_ratio', 'direction': 'max'},
    {'metric': 'exact_rail_fraction', 'direction': 'min'},
    {'metric': 'near_rail_fraction', 'direction': 'min'},
    {'metric': 'longest_exact_flatline_sec', 'direction': 'min'},
]
CHANNEL_VOTE_METRICS = {'acf', 'acf_freq_hz', 'band_power_ratio', 'ac_rms_counts',
    'baseline_median_counts', 'robust_span_p95_p05', 'ac_over_abs_baseline', 'skew',
    'exact_rail_fraction', 'near_rail_fraction', 'longest_exact_flatline_sec',
    'near_rail_max_run_sec', 'unique_fraction'}

ACC = ["accX", "accY", "accZ"]

REQUIRED = PPG + ACC + ["timestamp"]

PAIRS = {"green": ("green1", "green2"), "red": ("red1", "red2"), "ir": ("ir1", "ir2")}

from wear_scenarios import SCENARIOS

@dataclass
class Config:
    fs: float = 25.0
    acc_native_fs: float = 26.0
    target_duration: float = 300.0
    win_sec: float = 5.0
    step_sec: float = 1.0
    ppg_low: float = 0.5
    ppg_high: float = 4.0
    ppg_noise_low: float = 6.0
    ppg_noise_high: float = 10.0
    ppg_noise_rms_floor_counts: float = 1.0
    ppg_min: int = -8388608
    ppg_max: int = 8388607
    rail_margin_fraction: float = 0.005
    acc_g_per_count: float = 0.001952
    acc_full_scale_g: float = 8.0
    acc_near_fs_fraction: float = 0.95
    second_count_tol: int = 2
    second_ok_ratio: float = 0.98
    flatline_warn_sec: float = 2.0
    acf_good: float = 0.60
    acf_usable: float = 0.30
    corr_lag_samples: int = 3

HARDWARE = {
    "PPG": "GH3036, signed 24-bit RAW, 25 Hz/channel",
    "PPG_frontend": "BG cancel ON, DC cancel OFF, AGC OFF, DRE OFF",
    "green": "TIA 50kΩ, ADC_INT 29.5us",
    "red_ir": "TIA 25kΩ, ADC_INT 59.1us",
    "LED": "~5.96mA per active slot",
    "ACC": "LSM6DSOW ±8g, native 26Hz, raw>>3, then synchronized to PPG frames",
    "ACC_scale": "0.001952 g/count (~512 counts/g)",
    "timestamp": "device frame time, integer seconds in wear packet",
}

def max_true_run(m: np.ndarray) -> int:
    m=np.asarray(m,bool)
    if len(m)==0 or not np.any(m): return 0
    d=np.diff(np.r_[False,m,False].astype(np.int8)); s=np.where(d==1)[0]; e=np.where(d==-1)[0]
    return int(np.max(e-s))

def bandpass(x,fs,lo,hi):
    x=np.asarray(x,float)
    if len(x)<max(30,int(2*fs)) or not np.all(np.isfinite(x)): return np.full_like(x,np.nan)
    sos=butter(3,[lo/(fs/2),min(hi,0.95*fs/2)/(fs/2)],btype="bandpass",output="sos")
    try: return sosfiltfilt(sos,x)
    except Exception: return np.full_like(x,np.nan)

def snr_proxy(ac_rms, noise_rms, floor_counts):
    """Band RMS ratio, not true pulse SNR; invalid ratios stay blank in CSV."""
    if not np.isfinite(ac_rms) or not np.isfinite(noise_rms):
        return np.nan, 'RMS无效'
    if noise_rms <= floor_counts:
        return np.nan, '高频RMS不高于分母保护下限'
    if ac_rms <= 0:
        return np.nan, '目标频段RMS非正'
    return float(20 * (np.log10(ac_rms) - np.log10(noise_rms))), ''


def acf_peak(x,fs,fmin=.5,fmax=3.5):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    if len(x)<2*fs: return np.nan,np.nan
    x=x-np.mean(x); en=np.dot(x,x)
    if en<=0: return np.nan,np.nan
    ac=np.correlate(x,x,"full")[len(x)-1:]/en
    a=max(1,int(np.floor(fs/fmax))); b=min(len(ac)-1,int(np.ceil(fs/fmin)))
    if b<=a: return np.nan,np.nan
    k=a+int(np.argmax(ac[a:b+1])); return float(ac[k]),float(fs/k)

def spectral_ratio(x,fs,lo=.5,hi=4.0,total_lo=.1,total_hi=10.0):
    x=np.asarray(x,float)
    if len(x)<2*fs or not np.all(np.isfinite(x)): return np.nan,np.nan
    x=x-np.mean(x); w=np.hanning(len(x)); p=np.abs(np.fft.rfft(x*w))**2; f=np.fft.rfftfreq(len(x),1/fs)
    pm=(f>=lo)&(f<=hi); tm=(f>=total_lo)&(f<=min(total_hi,fs/2)); den=np.sum(p[tm])
    r=float(np.sum(p[pm])/den) if den>0 else np.nan
    dom=float(f[np.where(pm)[0][np.argmax(p[pm])]]) if np.any(pm) else np.nan
    return r,dom

def corr_abs(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float); m=np.isfinite(a)&np.isfinite(b)
    if np.sum(m)<10: return np.nan
    a=a[m]; b=b[m]
    if np.std(a)==0 or np.std(b)==0: return np.nan
    return float(abs(np.corrcoef(a,b)[0,1]))

def lagcorr(a,b,maxlag):
    best=(np.nan,np.nan)
    for lag in range(-maxlag,maxlag+1):
        if lag<0: aa,bb=a[-lag:],b[:lag]
        elif lag>0: aa,bb=a[:-lag],b[lag:]
        else: aa,bb=a,b
        c=corr_abs(aa,bb)
        if np.isfinite(c) and (not np.isfinite(best[0]) or c>best[0]): best=(c,lag)
    return best

def window_metrics(df: pd.DataFrame, path: Path, sid: Optional[int], c: Config) -> pd.DataFrame:
    n=int(round(c.win_sec*c.fs)); st=int(round(c.step_sec*c.fs)); out=[]
    for start in range(0,len(df)-n+1,st):
        s=df.iloc[start:start+n]; r={"file":path.name,"scenario_id":sid,"start_sec":start/c.fs,"end_sec":(start+n)/c.fs}
        ag=s[ACC].to_numpy(float)*c.acc_g_per_count; center=np.median(ag,axis=0); dyn=ag-center
        r["acc_sma_g"]=float(np.mean(np.sum(abs(dyn),axis=1)))
        r["acc_dynamic_rms_g"]=float(np.sqrt(np.mean(np.sum(dyn*dyn,axis=1))))
        norm=np.linalg.norm(ag,axis=1); r["acc_norm_median_g"]=float(np.median(norm)); r["acc_norm_std_g"]=float(np.std(norm,ddof=1))
        jerk=np.diff(ag,axis=0)*c.fs; r["acc_jerk_rms_g_s"]=float(np.sqrt(np.mean(np.sum(jerk*jerk,axis=1))))
        r["acc_axis_abs_max_g"]=float(np.max(abs(ag)))
        r["acc_near_fullscale_fraction"]=float(np.mean(np.any(abs(ag)>=c.acc_full_scale_g*c.acc_near_fs_fraction,axis=1)))
        best=(-np.inf,None,None); filt={}; acrms={}
        for col in PPG:
            raw=s[col].to_numpy(float); f=bandpass(raw,c.fs,c.ppg_low,c.ppg_high); filt[col]=f
            a,af=acf_peak(f,c.fs); br,dom=spectral_ratio(raw,c.fs,c.ppg_low,c.ppg_high)
            ac=float(np.sqrt(np.nanmean(f*f))) if np.any(np.isfinite(f)) else np.nan; acrms[col]=ac
            hf=bandpass(raw,c.fs,c.ppg_noise_low,c.ppg_noise_high)
            noise=float(np.sqrt(np.mean(hf*hf))) if np.all(np.isfinite(hf)) else np.nan
            proxy,proxy_note=snr_proxy(ac,noise,c.ppg_noise_rms_floor_counts)
            r[f"{col}_noise_rms_counts"]=noise
            r[f"{col}_snr_proxy_db"]=proxy
            r[f"{col}_snr_proxy_note"]=proxy_note
            base=float(np.median(raw)); span=float(np.quantile(raw,.95)-np.quantile(raw,.05))
            r[f"{col}_acf"]=a; r[f"{col}_acf_freq_hz"]=af; r[f"{col}_band_power_ratio"]=br
            r[f"{col}_ac_rms_counts"]=ac; r[f"{col}_baseline_median_counts"]=base; r[f"{col}_robust_span_p95_p05"]=span
            r[f"{col}_ac_over_abs_baseline"]=float(ac/abs(base)) if np.isfinite(ac) and abs(base)>1 else np.nan
            r[f"{col}_skew"]=float(skew(raw,bias=False))
            if np.isfinite(a) and a>best[0]: best=(a,col,f); r["best_ppg_band_power_ratio"]=br; r["best_ppg_dom_hz"]=dom
        r["best_ppg_acf"]=best[0] if np.isfinite(best[0]) else np.nan; r["best_ppg_channel"]=best[1]
        r["pulse_analysis_quality"]="PULSE_GOOD" if r["best_ppg_acf"]>=c.acf_good else ("PULSE_USABLE" if r["best_ppg_acf"]>=c.acf_usable else "PULSE_POOR")
        for color,(a,b) in PAIRS.items():
            r[f"{color}_pair_bandpass_corr_abs"]=corr_abs(filt[a],filt[b])
            aa,bb=acrms[a],acrms[b]; r[f"{color}_pair_ac_rms_ratio_max_min"]=float(max(aa,bb)/min(aa,bb)) if min(aa,bb)>0 else np.nan
        cs=[]
        if best[2] is not None:
            for col in ACC:
                af=bandpass(s[col].to_numpy(float),c.fs,c.ppg_low,c.ppg_high); cs.append(lagcorr(best[2],af,c.corr_lag_samples))
        cs=[z for z in cs if np.isfinite(z[0])]
        if cs:
            cc,lag=max(cs,key=lambda z:z[0]); r["ppg_acc_max_abs_corr_lagged"]=cc; r["ppg_acc_best_lag_ms"]=lag*1000/c.fs
        else: r["ppg_acc_max_abs_corr_lagged"]=np.nan; r["ppg_acc_best_lag_ms"]=np.nan
        out.append(r)
    return pd.DataFrame(out)

def note(sid,agg):
    if sid not in SCENARIOS:return "未知场景，仅做通用QC。"
    name,wear,motion=SCENARIOS[sid]; s=[]
    if wear=="wear" and motion=="static":s.append("静止佩戴：ACC应低；至少一路PPG通常有周期，但只做人工复核。")
    elif wear=="wear":s.append("走路佩戴：ACC高、PPG污染和PPG-ACC耦合升高是有效挑战，不删除。")
    elif motion=="static":s.append("静止未佩戴：PPG无需像脉搏；伪周期也应保留作为困难负样本。")
    else:s.append("运动未佩戴：ACC高且PPG可能被运动调制，是关键困难负样本。")
    if sid==15:s.append("强光重点看rail/近rail/基线漂移和削顶。")
    if sid in (13,14):s.append("温度会改变末梢灌注，PPG幅值变化先视作场景效应。")
    return " ".join(s)

BASE = Path(__file__).resolve().parent
CONFIG_DEFAULTS = asdict(Config(win_sec=5, step_sec=1, target_duration=300))
ISSUE_COLUMNS = ['subject_id', 'session_id', 'relative_path', 'scenario_id', 'scenario_name',
                 'scope', 'severity', 'metric', 'channel', 'observed', 'criterion',
                 'start_sec', 'end_sec', 'first_csv_row', 'last_csv_row', 'message', 'action']
REVIEW_RULES = [
    dict(metric='best_ppg_acf', low=None, high=None, scenarios=[1, 2, 3],
         label='静止佩戴周期性偏离复核范围'),
    dict(metric='acc_sma_g', low=None, high=None, scenarios=[], label='运动量偏离复核范围'),
    dict(metric='acc_jerk_rms_g_s', low=None, high=None, scenarios=[], label='加速度变化偏离复核范围'),
    dict(metric='ppg_acc_max_abs_corr_lagged', low=None, high=None, scenarios=[], label='PPG与运动耦合偏高'),
    dict(metric='green_pair_bandpass_corr_abs', low=None, high=None, scenarios=[], label='绿光双通道一致性偏低'),
    dict(metric='red_pair_bandpass_corr_abs', low=None, high=None, scenarios=[], label='红光双通道一致性偏低'),
    dict(metric='ir_pair_bandpass_corr_abs', low=None, high=None, scenarios=[], label='红外双通道一致性偏低'),
    *[dict(metric=f'{ch}_{metric}', low=None, high=None, scenarios=[], label=f'{ch} {label}')
      for ch in PPG for metric, label in [('ac_rms_counts', '脉动幅值偏离复核范围'),
                                         ('baseline_median_counts', '原始基线偏离复核范围'),
                                         ('ac_over_abs_baseline', '相对脉动幅值偏离复核范围')]],
]
METRIC_NAMES = {
    'acc_all_axes_flatline_max_run_sec': 'ACC三轴连续完全不变时长（秒）',
    'duration_by_samples_sec': '按样本数折算的采集时长（秒）',
    'longest_exact_flatline_sec': 'PPG连续完全不变时长（秒）',
    'exact_rail_sample_count': 'PPG命中数字边界的点数',
    'near_rail_sample_count': 'PPG接近数字边界的点数',
    'acc_axis_abs_max_g': 'ACC单轴最大绝对值（g）',
    'scenario_id': '场景编号', 'nonfinite_count': '缺失/非数值/无穷值点数',
    'non_integer_count': '非整数点数', 'out_of_range_count': '数值越界点数',
    'timestamp_backward_count': '时间戳倒退次数', 'missing_timestamp_seconds': '累计整秒缺口（秒）',
    'interior_second_row_count_ok_ratio': '内部秒采样行数合格比例',
    'excluded_feature_windows': '完整性问题影响的窗口数',
    'best_ppg_acf': '最佳PPG周期性（ACF）', 'acc_sma_g': 'ACC运动量（SMA，g）',
    'acc_jerk_rms_g_s': 'ACC变化速率（Jerk，g/s）',
    'ppg_acc_max_abs_corr_lagged': 'PPG与ACC的最大绝对相关',
    'green_pair_bandpass_corr_abs': '绿光双通道绝对相关',
    'red_pair_bandpass_corr_abs': '红光双通道绝对相关',
    'ir_pair_bandpass_corr_abs': '红外双通道绝对相关',
    'csv_read': 'CSV读取结果', 'required_columns_or_rows': '必要字段或样本数',
    'total_windows': '完整窗口数', 'timestamp_precision': '时间戳数值精度',
}


def metric_name(key):
    if key in METRIC_NAMES:
        return METRIC_NAMES[key]
    for suffix, label in [('ac_rms_counts', '脉动幅值（counts）'),
                          ('baseline_median_counts', 'RAW中位数基线（counts）'),
                          ('ac_over_abs_baseline', '相对脉动幅值')]:
        if key.endswith('_'+suffix):
            return key.removesuffix('_'+suffix)+' '+label
    return key


def load_config(path):
    spec = dict(qc=CONFIG_DEFAULTS.copy(), review_rules=REVIEW_RULES)
    if path:
        supplied = json.loads(Path(path).read_text(encoding='utf-8-sig'))
        unknown = set(supplied) - {'qc', 'review_rules', 'metadata', 'review_persistence', 'hardware_events', 'channel_selection', 'temperature_check'}
        if unknown:
            raise ValueError(f'未知配置段: {unknown}')
        unknown = set(supplied.get('qc', {})) - set(CONFIG_DEFAULTS)
        if unknown:
            raise ValueError(f'未知QC参数: {unknown}')
        spec['qc'].update(supplied.get('qc', {}))
        spec['review_rules'] = supplied.get('review_rules', REVIEW_RULES)
        spec['metadata'] = supplied.get('metadata', {})
        spec['review_persistence'] = supplied.get('review_persistence', {})
        spec['hardware_events'] = supplied.get('hardware_events', {})
        spec['channel_selection'] = supplied.get('channel_selection', {})
        spec['temperature_check'] = supplied.get('temperature_check', {})
    selection = spec.setdefault('channel_selection', {})
    if not isinstance(selection, dict) or set(selection)-{'metrics'}:
        raise ValueError('channel_selection只支持metrics列表')
    selection.setdefault('metrics', [dict(rule) for rule in CHANNEL_VOTE_DEFAULTS])
    vote_rules = selection['metrics']
    if not isinstance(vote_rules, list) or not vote_rules:
        raise ValueError('channel_selection.metrics必须是非空列表')
    seen = set()
    for rule in vote_rules:
        if not isinstance(rule, dict) or set(rule) != {'metric', 'direction'}:
            raise ValueError('每个通道投票项必须包含metric和direction')
        if rule['metric'] not in CHANNEL_VOTE_METRICS or rule['direction'] not in ('min', 'max'):
            raise ValueError('通道投票指标未知，或direction不是min/max')
        if rule['metric'] in seen:
            raise ValueError('通道投票指标不能重复，以免同一指标重复投票')
        seen.add(rule['metric'])
    persistence = dict(enabled=True, mode='any_rule', min_span_sec=10.0)
    hardware = dict(ppg_flatline_min_sec=2.0, acc_flatline_min_sec=2.0,
                    ppg_rail_min_sec=0.0, acc_near_fullscale_min_sec=0.0,
                    simultaneous_min_sec=2.0)
    for name, defaults in [('review_persistence', persistence), ('hardware_events', hardware)]:
        provided = spec.get(name, {})
        if not isinstance(provided, dict) or set(provided)-set(defaults):
            raise ValueError(f'{name}: 未知配置字段或配置不是对象')
        defaults.update(provided)
        spec[name] = defaults
    if type(persistence['enabled']) is not bool or persistence['mode'] != 'any_rule':
        raise ValueError('review_persistence: enabled须为布尔值，mode须为any_rule')
    for value in [persistence['min_span_sec'], *hardware.values()]:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError('事件时长必须是非负有限数值')
    temperature = dict(enabled=True, zero_expected_scenarios=[14], zero_run_min_sec=2.0)
    provided = spec.get('temperature_check', {})
    if not isinstance(provided, dict) or set(provided)-set(temperature):
        raise ValueError('temperature_check: 未知字段或配置不是对象')
    temperature.update(provided)
    if type(temperature['enabled']) is not bool:
        raise ValueError('temperature_check.enabled须为布尔值')
    expected = temperature['zero_expected_scenarios']
    if not isinstance(expected, list) or not expected or any(type(x) is not int or x not in SCENARIOS for x in expected) or len(set(expected)) != len(expected):
        raise ValueError('temperature_check.zero_expected_scenarios须为不重复的1～16整数列表')
    duration = temperature['zero_run_min_sec']
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration < 0:
        raise ValueError('temperature_check.zero_run_min_sec须为非负有限秒数')
    spec['temperature_check'] = temperature
    c = Config(**spec['qc'])
    if not all(math.isfinite(float(x)) for x in spec['qc'].values()):
        raise ValueError('QC参数必须为有限数值')
    if c.fs <= 0 or c.win_sec < 2 or c.step_sec <= 0 or c.target_duration <= 0:
        raise ValueError('采样率、步长、时长必须为正数，窗口至少2秒')
    if c.fs * c.win_sec < 50 or not 0 < c.ppg_low < c.ppg_high < c.fs / 2:
        raise ValueError('滤波频带必须在Nyquist内；V2特征至少需要50点')
    if not c.ppg_high < c.ppg_noise_low < c.ppg_noise_high <= .95*c.fs/2:
        raise ValueError('高频参考频带须高于PPG目标频带，且上限不超过0.95倍Nyquist频率')
    if c.ppg_noise_rms_floor_counts <= 0:
        raise ValueError('ppg_noise_rms_floor_counts必须大于0')
    if not 0 <= c.acf_usable <= c.acf_good <= 1:
        raise ValueError('ACF必须满足0 <= usable <= good <= 1')
    if not 0 <= c.rail_margin_fraction < .5 or not 0 < c.acc_near_fs_fraction <= 1:
        raise ValueError('rail边距必须在[0,0.5)，ACC量程比例在(0,1]')
    if c.acc_g_per_count <= 0 or c.acc_full_scale_g <= 0 or c.flatline_warn_sec <= 0:
        raise ValueError('ACC换算、量程及平线时长必须为正')
    if not 0 < c.second_ok_ratio <= 1 or c.second_count_tol < 0:
        raise ValueError('内部秒合格比例必须在(0,1]，行数容差不能负')
    for key in ['corr_lag_samples', 'second_count_tol']:
        if int(getattr(c, key)) != getattr(c, key) or getattr(c, key) < 0:
            raise ValueError(f'{key}必须是非负整数')
    for key in ['win_sec', 'step_sec']:
        if abs(c.fs * getattr(c, key) - round(c.fs * getattr(c, key))) > 1e-9:
            raise ValueError(f'{key}必须对应整数采样点')
    for rule in spec['review_rules']:
        if not isinstance(rule.get('metric'), str):
            raise ValueError('每条复核规则必须指定metric')
        for key in ['low', 'high']:
            value = rule.get(key)
            if value is not None and not math.isfinite(float(value)):
                raise ValueError('复核阈值必须是有限数值或null')
        if rule.get('low') is not None and rule.get('high') is not None and rule['low'] > rule['high']:
            raise ValueError('复核下限不能大于上限')
        if any(int(x) != x or x not in SCENARIOS for x in rule.get('scenarios', [])):
            raise ValueError('scenarios必须为1~16的场景编号')
        condition = rule.get('condition')
        if condition is not None:
            if not isinstance(condition, dict) or not isinstance(condition.get('metric'), str) or not math.isfinite(float(condition.get('low', float('nan')))):
                raise ValueError('规则condition需要metric和有限数值low')
    return c, spec


def number(x):
    if x is None or pd.isna(x):
        return '无法计算'
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    return f'{float(x):.6g}' if isinstance(x, (float, int, np.number)) else str(x)


def runs(mask):
    delta = np.diff(np.r_[False, np.asarray(mask, bool), False].astype(int))
    return list(zip(np.where(delta == 1)[0], np.where(delta == -1)[0]))


def equal_longest(x):
    """Do not concatenate across NaN/Inf; flatline duration counts all samples."""
    x = np.asarray(x)
    if len(x) == 0:
        return 0, 0, 0
    finite = np.all(np.isfinite(x), axis=1) if x.ndim == 2 else np.isfinite(x)
    eq = np.all(x[1:] == x[:-1], axis=1) if x.ndim == 2 else x[1:] == x[:-1]
    eq = eq & finite[1:] & finite[:-1]
    rr = runs(eq)
    if not rr:
        ids = np.flatnonzero(finite)
        return (1, int(ids[0]), int(ids[0])+1) if len(ids) else (0, 0, 0)
    a, b = max(rr, key=lambda pair: pair[1] - pair[0])
    return int(b-a+1), int(a), int(b+1)


def identity(path, root, manifest):
    rel = path.resolve().relative_to(root.resolve()).as_posix()
    subject = rel.split('/')[0] if '/' in rel else path.parent.name
    entry = manifest.get(rel, {})
    sid = entry.get('scenario_id')
    if sid is None and re.fullmatch(r'(?:[1-9]|1[0-6])', path.stem):
        sid = int(path.stem)
    if sid is not None and sid not in SCENARIOS:
        raise ValueError(f'{rel}: scenario_id应为1~16或空')
    scene = SCENARIOS.get(sid, ('场景待确认', 'unknown', 'unknown'))
    return dict(subject_id=str(entry.get('subject_id') or subject), session_id=rel,
                relative_path=rel, file=path.name, scenario_id=sid,
                scenario_name=scene[0], wear_label=scene[1], motion_label=scene[2],
                scenario_source='manifest' if entry.get('scenario_id') else ('filename' if sid else 'unconfirmed'))


def add_issue(issues, ident, severity, metric, observed, criterion, message, action,
              channel='', scope='file', start=None, end=None, first=None, last=None):
    issues.append({**{k: ident[k] for k in ISSUE_COLUMNS if k in ident},
                   'scope': scope, 'severity': severity, 'metric': metric, 'channel': channel,
                   'observed': observed, 'criterion': criterion, 'start_sec': start,
                   'end_sec': end, 'first_csv_row': first, 'last_csv_row': last,
                   'message': message, 'action': action})


def mark_bad(issues, ident, mask, severity, metric, criterion, message, c, values=None, channel=''):
    ids = np.flatnonzero(mask)
    if not len(ids):
        return
    lo, hi = int(ids[0]), int(ids[-1])
    obs = f'{len(ids)}点'
    if values is not None:
        obs += f'; 首个值={number(np.asarray(values)[lo])}'
    add_issue(issues, ident, severity, metric, obs, criterion, message,
              '定位异常行并核对导出、协议或采集链路；受影响窗口不参与特征标定',
              channel=channel, start=lo/c.fs, end=(hi+1)/c.fs, first=lo+2, last=hi+2)


def inspect_integrity(df, ident, c, issues):
    """Returns row fault mask and separate format/completeness/sensor facts."""
    n = len(df)
    m = dict(samples=n, duration_by_samples_sec=n/c.fs, duplicate_row_count=int(df.duplicated().sum()))
    bad = np.zeros(n, bool)
    rail_channels, near_channels = [], []
    for col in REQUIRED:
        x = df[col].to_numpy(float)
        nonfinite = ~np.isfinite(x)
        m[f'{col}_nonfinite_count'] = int(nonfinite.sum())
        bad |= nonfinite
        mark_bad(issues, ident, nonfinite, 'FAIL', 'nonfinite_count', '必须为有限数值',
                 '核心列存在缺失、非数值或无穷值', c, x, col)
        frac = np.isfinite(x) & (np.abs(x - np.rint(x)) > 1e-6)
        bad |= frac
        mark_bad(issues, ident, frac, 'FAIL', 'non_integer_count', '必须为整数',
                 'RAW/ACC/秒级时间戳存在非整数', c, x, col)
        if col in PPG + ACC:
            low, high = (c.ppg_min, c.ppg_max) if col in PPG else (-32768, 32767)
            oor = np.isfinite(x) & ((x < low) | (x > high))
            bad |= oor
            m[f'{col}_out_of_range_count'] = int(oor.sum())
            mark_bad(issues, ident, oor, 'FAIL', 'out_of_range_count', f'{low} <= {col} <= {high}',
                     '信号超出当前传输格式允许的数值范围', c, x, col)
        if col in PPG:
            count, a, b = equal_longest(x)
            m[f'{col}_longest_exact_flatline_sec'] = count/c.fs
            if count/c.fs >= c.flatline_warn_sec:
                add_issue(issues, ident, 'WARN', 'longest_exact_flatline_sec', count/c.fs,
                          f'>= {c.flatline_warn_sec} s', 'PPG连续完全不变，需结合未佩戴/塞纸/饱和场景复核',
                          '保留并复核；平线本身不能证明采集损坏', col, start=a/c.fs, end=b/c.fs, first=a+2, last=b+1)
            finite = np.isfinite(x)
            valid = finite & (x >= c.ppg_min) & (x <= c.ppg_max)
            exact = valid & ((x == c.ppg_min) | (x == c.ppg_max))
            margin = (c.ppg_max-c.ppg_min)*c.rail_margin_fraction
            near = valid & ((x <= c.ppg_min+margin) | (x >= c.ppg_max-margin))
            denom = max(1, int(finite.sum()))
            m[f'{col}_exact_rail_fraction'] = exact.sum()/denom
            m[f'{col}_near_rail_fraction'] = near.sum()/denom
            if exact.any():
                rail_channels.append(col)
                mark_bad(issues, ident, exact, 'WARN', 'exact_rail_sample_count',
                         f'等于 {c.ppg_min} 或 {c.ppg_max}', 'PPG命中数字边界，可能饱和/削顶', c, x, col)
                issues[-1]['action'] = '标记SENSOR_LIMITED并保留佩戴检测挑战数据；复核波形'
            if near.any():
                near_channels.append(col)
                mark_bad(issues, ident, near, 'WARN', 'near_rail_sample_count',
                         f'<= {c.ppg_min+margin:.3f} 或 >= {c.ppg_max-margin:.3f} counts',
                         'PPG进入暂定近数字边界区域', c, x, col)
                issues[-1]['action'] = '保留并观察近边界比例/持续时间；模拟线性范围需台架确认'
    ts = df.timestamp.to_numpy(float)
    finite_ts = np.isfinite(ts) & (ts == np.rint(ts))
    # Timestamp integers beyond exact float precision are not trustworthy.
    huge = finite_ts & (np.abs(ts) > 2**53-1)
    bad |= huge
    mark_bad(issues, ident, huge, 'FAIL', 'timestamp_precision', '|timestamp| <= 2^53-1',
             '时间戳超出浮点可精确表示整数范围', c, ts, 'timestamp')
    finite_ts &= ~huge
    delta = np.diff(ts)
    backwards = np.isfinite(delta) & (delta < 0)
    gaps = np.isfinite(delta) & (delta > 1)
    m['timestamp_backward_count'] = int(backwards.sum())
    m['timestamp_gap_boundary_count'] = int(gaps.sum())
    gap_rows = np.flatnonzero(gaps) + 1
    m['missing_timestamp_seconds'] = int(np.sum(delta[gaps]-1)) if gaps.any() else 0
    m['longest_timestamp_gap_sec'] = float(np.max(delta[gaps]-1)) if gaps.any() else 0
    for mask, key, criterion, msg in [
        (backwards, 'timestamp_backward_count', '时间戳非递减', '设备秒级时间戳倒退'),
        (gaps, 'missing_timestamp_seconds', '相邻时间戳差 <= 1 s（严格完整性规则）', '时间戳出现整秒缺口')]:
        for a in np.flatnonzero(mask):
            bad[a:a+2] = True
        if mask.any():
            a = int(np.flatnonzero(mask)[0])
            add_issue(issues, ident, 'FAIL', key, m[key], criterion, msg,
                      '核对丢包/时间戳；跨边界窗口排除，完整片段可独立复核', 'timestamp',
                      start=a/c.fs, end=(a+2)/c.fs, first=a+2, last=a+3)
    good_ts = ts[finite_ts]
    if len(good_ts):
        counts = pd.Series(good_ts).value_counts().sort_index()
        interior = counts.iloc[1:-1] if len(counts) > 2 else counts
        ok = interior.between(c.fs-c.second_count_tol, c.fs+c.second_count_tol)
        ratio = float(ok.mean())
        m['wallclock_span_sec'] = float(good_ts.max()-good_ts.min()+1)
        m['estimated_rows_per_wallclock_sec'] = n/m['wallclock_span_sec']
        m['interior_second_row_count_ok_ratio'] = ratio
        m['interior_second_row_count_min'] = int(interior.min())
        m['interior_second_row_count_max'] = int(interior.max())
        m['interior_second_bad_count'] = int((~ok).sum())
        suspect = np.isin(ts, interior.index[~ok])
        bad |= suspect
        if (~ok).any():
            a = int(np.flatnonzero(suspect)[0])
            add_issue(issues, ident, 'FAIL' if ratio < c.second_ok_ratio else 'WARN',
                      'interior_second_row_count_ok_ratio', ratio,
                      f'>= {c.second_ok_ratio}; 每个内部秒 {c.fs-c.second_count_tol:g}~{c.fs+c.second_count_tol:g} 行',
                      f'内部秒异常{(~ok).sum()}个，实测每秒行数范围{interior.min()}~{interior.max()}',
                      '核对同步输出/丢包；异常秒涉及的窗口不参与特征标定', 'timestamp',
                      start=a/c.fs, first=a+2)
    else:
        m.update(wallclock_span_sec=np.nan, interior_second_row_count_ok_ratio=np.nan)
    count, a, b = equal_longest(df[ACC].to_numpy(float))
    m['acc_all_axes_flatline_max_run_sec'] = count/c.fs
    if count/c.fs >= c.flatline_warn_sec:
        frozen = df[ACC].iloc[a].to_numpy(float)
        add_issue(issues, ident, 'WARN', 'acc_all_axes_flatline_max_run_sec', count/c.fs,
                  f'>= {c.flatline_warn_sec} s',
                  'ACC三轴连续完全相同；固定counts='+str(frozen.tolist())+
                  ('；三轴全0不应当作正常静止运动量' if np.all(frozen==0) else ''),
                  '核对ACC启用/导出/缓存；全0段的运动特征不可用，PPG保留复核' if np.all(frozen==0)
                  else '结合桌面静置场景与数据链路复核，不自动删除', 'accX/accY/accZ',
                  start=a/c.fs, end=b/c.fs, first=a+2, last=b+1)
    ag = df[ACC].to_numpy(float)*c.acc_g_per_count
    finite_ag = ag[np.isfinite(ag)]
    m['acc_axis_abs_max_g'] = float(np.max(abs(finite_ag))) if len(finite_ag) else np.nan
    near_acc = np.any(abs(ag) >= c.acc_full_scale_g*c.acc_near_fs_fraction, axis=1)
    m['acc_near_fullscale_row_fraction'] = float(near_acc.mean())
    if near_acc.any():
        mark_bad(issues, ident, near_acc, 'WARN', 'acc_axis_abs_max_g',
                 f'|任一轴| >= {c.acc_full_scale_g*c.acc_near_fs_fraction:g} g',
                 'ACC接近量程边界', c, channel='ACC')
        issues[-1]['observed'] = m['acc_axis_abs_max_g']
        issues[-1]['action'] = '标记量程受限并保留，核对撞击/运动/量程换算'
    m['any_ppg_exact_rail'] = bool(rail_channels)
    m['sensor_limited'] = bool(rail_channels or near_acc.any())
    m['near_rail_review'] = bool(near_channels)
    m['suspect_row_count'] = int(bad.sum())
    return m, bad


def metrics_for_valid_windows(df, bad, path, sid, c):
    n, st = round(c.win_sec*c.fs), round(c.step_sec*c.fs)
    starts = np.arange(0, max(0, len(df)-n+1), st, dtype=int)
    prefix = np.r_[0, np.cumsum(bad)]
    valid = (prefix[starts+n]-prefix[starts]) == 0
    chunks = []
    # Batch contiguous valid windows while preserving the original sample grid.
    for a, b in runs(valid):
        offset = int(starts[a])
        end = int(starts[b-1])+n
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Precision loss occurred')
            w = window_metrics(df.iloc[offset:end], path, sid, c)
        w['start_sec'] += offset/c.fs
        w['end_sec'] += offset/c.fs
        chunks.append(w)
    w = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    invalid = pd.DataFrame({'start_sec': starts[~valid]/c.fs, 'end_sec': (starts[~valid]+n)/c.fs})
    return w, invalid, len(starts)


def add_window_hardware(w, df, c):
    n = round(c.win_sec*c.fs)
    for col in PPG:
        exact, near, flat, near_run, unique = [], [], [], [], []
        for start in w.start_sec:
            a = round(start*c.fs)
            x = df[col].iloc[a:a+n].to_numpy(float)
            margin = (c.ppg_max-c.ppg_min)*c.rail_margin_fraction
            em = (x == c.ppg_min) | (x == c.ppg_max)
            nm = (x <= c.ppg_min+margin) | (x >= c.ppg_max-margin)
            exact.append(float(em.mean()))
            near.append(float(nm.mean()))
            flat.append(equal_longest(x)[0]/c.fs)
            near_run.append(max_true_run(nm)/c.fs)
            unique.append(len(np.unique(x))/len(x))
        w[f'{col}_exact_rail_fraction'] = exact
        w[f'{col}_near_rail_fraction'] = near
        w[f'{col}_longest_exact_flatline_sec'] = flat
        w[f'{col}_near_rail_max_run_sec'] = near_run
        w[f'{col}_unique_fraction'] = unique
    w['max_ppg_exact_rail_fraction'] = w[[f'{col}_exact_rail_fraction' for col in PPG]].max(axis=1)
    w['max_ppg_near_rail_fraction'] = w[[f'{col}_near_rail_fraction' for col in PPG]].max(axis=1)
    w['max_ppg_exact_flatline_sec'] = w[[f'{col}_longest_exact_flatline_sec' for col in PPG]].max(axis=1)
    w['pulse_analysis_quality'] = np.select(
        [w.best_ppg_acf.isna(), w.best_ppg_acf >= c.acf_good, w.best_ppg_acf >= c.acf_usable],
        ['PULSE_UNAVAILABLE', 'PULSE_GOOD', 'PULSE_USABLE'], default='PULSE_POOR')


def select_ppg_channels(w, spec):
    """Equal metric votes; preserve every tie, including per-metric ties.

    Legacy best_ppg_acf/frequency/band-power/coupling remain ACF-based diagnostics.
    They do not silently change semantics when the voted channel changes.
    """
    if w.empty:
        return
    valid = w.get('feature_valid', pd.Series(True, index=w.index)).fillna(False).astype(bool).to_numpy()
    stale = [col for col in w if col.startswith(('best_channels_by_', 'best_value_by_'))]
    w.drop(columns=stale, inplace=True)
    votes = np.zeros((len(w), len(PPG)), dtype=int)
    available = np.zeros_like(votes)
    for rule in spec['channel_selection']['metrics']:
        metric = rule['metric']
        cols = [f'{ch}_{metric}' for ch in PPG]
        if not set(cols).issubset(w) and valid.any():
            raise ValueError(f'通道投票缺少{metric}特征，请完整运行QC')
        values = w.reindex(columns=cols).apply(pd.to_numeric, errors='coerce').to_numpy(float)
        finite = np.isfinite(values) & valid[:, None]
        available += finite
        padded = np.where(finite, values, -np.inf if rule['direction']=='max' else np.inf)
        best = padded.max(axis=1) if rule['direction']=='max' else padded.min(axis=1)
        best[~finite.any(axis=1)] = np.nan
        ties = finite & np.isclose(values, best[:, None], rtol=1e-9, atol=1e-12)
        votes += ties
        w[f'best_value_by_{metric}'] = best
        w[f'best_channels_by_{metric}'] = ['; '.join(ch for ch, hit in zip(PPG, row) if hit) for row in ties]
    maximum = votes.max(axis=1)
    winners = (votes == maximum[:, None]) & (maximum[:, None] > 0) & valid[:, None]
    w['best_ppg_channel'] = ['; '.join(ch for ch, hit in zip(PPG, row) if hit) for row in winners]
    w['best_ppg_vote_count'] = np.where(valid & (maximum > 0), maximum, np.nan)
    w['best_ppg_tie_count'] = winners.sum(axis=1)
    for j, ch in enumerate(PPG):
        w[f'{ch}_best_vote_count'] = np.where(valid, votes[:, j], np.nan)
        w[f'{ch}_vote_available_metrics'] = np.where(valid, available[:, j], np.nan)
    # Match the strict first-maximum choice used by window_metrics for legacy diagnostics.
    acfs = w.reindex(columns=[f'{ch}_acf' for ch in PPG]).to_numpy(float)
    finite_acfs = np.isfinite(acfs) & valid[:, None]
    maximum_indices = np.where(finite_acfs, acfs, -np.inf).argmax(axis=1)
    w['acf_reference_channel'] = [PPG[j] if ok else '' for j,ok in zip(maximum_indices, finite_acfs.any(axis=1))]
    w['ppg_channel_selection_method'] = np.where(maximum > 0, 'metric_vote', 'UNAVAILABLE')


def invalidate_zero_acc(w, df, c):
    """Zero RAW on all axes lacks gravity; don't teach static thresholds from it.

    Keep PPG features. A >=flatline_warn_sec all-zero run within a window makes
    ACC-dependent features unavailable pending firmware/export verification.
    """
    if w.empty:
        return
    n = round(c.win_sec*c.fs)
    zero = np.all(df[ACC].to_numpy(float)==0, axis=1)
    valid = []
    for start in w.start_sec:
        a = round(float(start)*c.fs)
        valid.append(max_true_run(zero[a:a+n])/c.fs < c.flatline_warn_sec)
    if 'feature_valid' in w:
        valid = np.asarray(valid) & w.feature_valid.to_numpy(bool)
    w['acc_feature_valid'] = valid
    for col in w:
        if (col.startswith('acc_') and col != 'acc_feature_valid') or col.startswith('ppg_acc_'):
            w.loc[~w.acc_feature_valid, col] = np.nan
    w['acc_feature_note'] = np.where(w.acc_feature_valid, '',
        'ACC全0段达到平线复核时长，或窗口采集完整性异常；运动特征未用于标定')


def apply_review_rules(w, ident, rules, issues):
    w['signal_review_reasons'] = ''
    for rule in rules:
        metric = rule['metric']
        if rule.get('low') is None and rule.get('high') is None:
            continue
        if metric not in w:
            raise ValueError(f'复核规则metric不存在: {metric}')
        if rule.get('scenarios') and ident['scenario_id'] not in rule['scenarios']:
            continue
        v = w[metric]
        low, high = rule.get('low'), rule.get('high')
        mask = review_rule_mask(w, rule)
        if not mask.any():
            continue
        label = rule.get('label') or metric
        criterion = f'复核范围: [{low if low is not None else "不限"}, {high if high is not None else "不限"}]'
        w.loc[mask, 'signal_review_reasons'] += label + '; '
        worst = v[mask].idxmin() if low is not None and (v[mask] < low).any() else v[mask].idxmax()
        r = w.loc[worst]
        if rule.get('condition'):
            criterion += f'; 仅当{rule["condition"]["metric"]}>={rule["condition"]["low"]:g}'
        add_issue(issues, ident, 'REVIEW', metric, float(r[metric]), criterion,
                  f'{label}，{int(mask.sum())}个重叠窗口触发，列出最偏离窗口',
                  '查看代表窗口并人工标注；此项不自动判为采集坏或删除',
                  scope='window', start=r.start_sec, end=r.end_sec)


def analyze_file(path, root, manifest, c, spec):
    ident = identity(path, root, manifest)
    summary, issues = ident.copy(), []
    if ident['scenario_id'] is None:
        add_issue(issues, ident, 'LABEL', 'scenario_id', '未知', '需有可靠场景映射',
                  '文件名没有1~16场景编号，场景待确认', '在scenario_manifest.csv填写确认后的scenario_id')
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        add_issue(issues, ident, 'FAIL', 'csv_read', str(exc), 'CSV能正常读取',
                  '文件无法读取', '核对导出文件')
        summary.update(integrity_status='FAIL', plan_status='UNKNOWN', total_windows=0,
                       valid_feature_windows=0, excluded_windows=0, duration_by_samples_sec=np.nan,
                       sensor_limited=False)
        return summary, pd.DataFrame(), issues, []
    missing = [col for col in REQUIRED if col not in df]
    if missing or df.empty:
        add_issue(issues, ident, 'FAIL', 'required_columns_or_rows', ','.join(missing) or '0行',
                  '需有6路PPG、3轴ACC、timestamp且非空', '缺少必要字段或文件无数据', '核对导出字段/采集')
        summary.update(integrity_status='FAIL', plan_status='UNKNOWN', total_windows=0,
                       valid_feature_windows=0, excluded_windows=0, duration_by_samples_sec=np.nan,
                       sensor_limited=False)
        return summary, pd.DataFrame(), issues, []
    for col in REQUIRED:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    facts, bad = inspect_integrity(df, ident, c, issues)
    summary.update(facts)
    summary['temperature_event_count'] = record_temperature_issues(df, ident, c, spec, issues)
    summary['plan_status'] = 'PASS' if facts['duration_by_samples_sec'] >= c.target_duration else 'FAIL'
    if summary['plan_status'] == 'FAIL':
        add_issue(issues, ident, 'PLAN', 'duration_by_samples_sec', facts['duration_by_samples_sec'],
                  f'>= {c.target_duration:g} s', '按样本数折算的有效采集时长未达到方案要求',
                  '核对提前结束或丢包；此项不自动证明场景执行错误')
    summary['integrity_status'] = 'FAIL' if any(i['severity']=='FAIL' for i in issues) else (
        'WARN' if any(i['severity']=='WARN' for i in issues) else 'PASS')
    w, invalid, total = metrics_for_valid_windows(df, bad, path, ident['scenario_id'], c)
    summary.update(total_windows=total, valid_feature_windows=len(w), excluded_windows=len(invalid))
    for a, b in runs(np.isin(np.arange(total),
                             np.rint(invalid.start_sec*c.fs/round(c.step_sec*c.fs)).astype(int))):
        add_issue(issues, ident, 'EXCLUDE', 'excluded_feature_windows', b-a,
                  '窗口不包含异常格式点、异常秒或跨时间戳缺口',
                  '受采集完整性问题影响，未计算信号特征',
                  '仅排除此段特征标定，原始记录保留供定位', scope='window',
                  start=a*c.step_sec, end=(b-1)*c.step_sec+c.win_sec)
    if not total:
        add_issue(issues, ident, 'WARN', 'total_windows', 0, f'至少{c.win_sec:g}秒',
                  '记录不足一个完整窗口', '延长采集或核对文件')
    reviews = []
    if not w.empty:
        add_window_hardware(w, df, c)
        invalidate_zero_acc(w, df, c)
        for k, value in ident.items():
            w[k] = value
        w['feature_valid'] = True
        select_ppg_channels(w, spec)
        apply_review_rules(w, ident, spec['review_rules'], issues)
        for col in w.select_dtypes(include='number'):
            if col in {'scenario_id', 'start_sec', 'end_sec'}:
                continue
            vals = w[col].replace([np.inf, -np.inf], np.nan)
            for name, q in [('p05', .05), ('p10', .1), ('p25', .25), ('median', .5), ('p75', .75), ('p90', .9), ('p95', .95)]:
                summary[f'{col}_{name}'] = float(vals.quantile(q))
        summary['pulse_good_window_fraction'] = float((w.pulse_analysis_quality=='PULSE_GOOD').mean())
        summary['pulse_unavailable_window_fraction'] = float((w.pulse_analysis_quality=='PULSE_UNAVAILABLE').mean())
        summary['acc_unavailable_windows'] = int((~w.acc_feature_valid).sum())
        reviews = select_reviews(w, ident)
    # Retain excluded windows as explicit rows, without fabricated signal features.
    if not invalid.empty:
        for idx in sorted(set([0, len(invalid)//2])):
            r = invalid.iloc[idx]
            reviews.append({**ident, 'start_sec': float(r.start_sec), 'end_sec': float(r.end_sec),
                            'selection_reason': '采集完整性异常窗口（特征已排除）',
                            'best_ppg_channel': '', 'best_ppg_acf': np.nan, 'acc_sma_g': np.nan,
                            'ppg_acc_max_abs_corr_lagged': np.nan, 'manual_label': '',
                            'pulse_label': '', 'motion_label_manual': '', 'coupling_label': '',
                            'scenario_confirmed': '', 'notes': ''})
        for k, value in ident.items():
            invalid[k] = value
        invalid['feature_valid'] = False
        invalid['acc_feature_valid'] = False
        invalid['pulse_analysis_quality'] = 'FEATURE_EXCLUDED'
        invalid['signal_review_reasons'] = '采集格式/时间戳/每秒行数问题，未计算特征'
        w = pd.concat([w, invalid], ignore_index=True).sort_values('start_sec').reset_index(drop=True)
    summary['fail_reasons'] = ' | '.join(i['message'] for i in issues if i['severity']=='FAIL')
    summary['warn_reasons'] = ' | '.join(i['message'] for i in issues if i['severity']=='WARN')
    summary['scenario_interpretation'] = note(ident['scenario_id'], {})
    summary['signal_review_issue_count'] = sum(i['severity']=='REVIEW' for i in issues)
    return summary, w, issues, reviews


def select_reviews(w, ident):
    chosen = {}
    def choose(idx, reason):
        if idx is not None:
            chosen.setdefault(idx, []).append(reason)
    choose(w.index[0], '开始'); choose(w.index[len(w)//2], '中间'); choose(w.index[-1], '结束')
    for metric, high, label in [('best_ppg_acf', False, 'ACF最低'), ('best_ppg_acf', True, 'ACF最高'),
                               ('acc_sma_g', True, '运动量最高'),
                               ('max_ppg_exact_rail_fraction', True, '数字触顶最多'),
                               ('max_ppg_near_rail_fraction', True, '近边界最多'),
                               ('ppg_acc_max_abs_corr_lagged', True, '运动耦合最高'),
                               ('max_ppg_exact_flatline_sec', True, 'PPG同值段最长')]:
        v = w[metric].dropna()
        if len(v):
            if metric in {'max_ppg_exact_rail_fraction', 'max_ppg_near_rail_fraction'} and v.max() == 0:
                continue
            choose(v.idxmax() if high else v.idxmin(), label)
    result = []
    for idx, reasons in chosen.items():
        r = w.loc[idx]
        result.append({**ident, 'start_sec': float(r.start_sec), 'end_sec': float(r.end_sec),
                       'selection_reason': '/'.join(reasons), 'best_ppg_channel': r.best_ppg_channel,
                       'acf_reference_channel': r.get('acf_reference_channel', ''),
                       'best_ppg_vote_count': r.get('best_ppg_vote_count', np.nan),
                       'best_ppg_acf': r.best_ppg_acf, 'acc_sma_g': r.acc_sma_g,
                       'ppg_acc_max_abs_corr_lagged': r.ppg_acc_max_abs_corr_lagged,
                       'manual_label': '', 'pulse_label': '', 'motion_label_manual': '',
                       'coupling_label': '', 'scenario_confirmed': '', 'notes': ''})
    return result


def weighted_quantile(values, weights, qs):
    values, weights = np.asarray(values), np.asarray(weights)
    ids = np.argsort(values)
    values, weights = values[ids], weights[ids]
    cdf = np.cumsum(weights)/weights.sum()
    return [float(values[min(np.searchsorted(cdf, q), len(values)-1)]) for q in qs]


def distributions(w, out):
    """Each recording has equal total weight, without claiming window independence."""
    if w.empty or 'feature_valid' not in w:
        return pd.DataFrame()
    good = w[w.feature_valid & w.scenario_id.notna()].copy()
    metrics = [col for col in good.select_dtypes(include='number')
               if col not in {'scenario_id', 'start_sec', 'end_sec'}]
    rows = []
    for sid, group in good.groupby('scenario_id'):
        for metric in metrics:
            g = group[['session_id', 'subject_id', metric]].replace([np.inf, -np.inf], np.nan).dropna(subset=[metric])
            if g.empty:
                continue
            weights = 1/g.groupby('session_id')[metric].transform('count').to_numpy()
            qs = weighted_quantile(g[metric], weights, [.05, .1, .25, .5, .75, .9, .95])
            row = dict(scenario_id=int(sid), scenario_name=SCENARIOS[int(sid)][0], metric=metric,
                       sessions=g.session_id.nunique(), subjects=g.subject_id.nunique(),
                       overlapping_windows=len(g), method='equal_recording_weighted_ECDF',
                       **dict(zip(['p05', 'p10', 'p25', 'median', 'p75', 'p90', 'p95'], qs)))
            med = g.groupby('session_id')[metric].median()
            row.update(recording_median_p05=float(med.quantile(.05)),
                       recording_median_p50=float(med.median()), recording_median_p95=float(med.quantile(.95)))
            rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(out/'scenario_distributions.csv', index=False, encoding='utf-8-sig')
    return result


def svg_trace(x, width=780, height=100):
    x = np.asarray(x, float)
    finite = x[np.isfinite(x)]
    if not len(finite):
        return '<p>该通道无法绘图：没有有限数值</p>'
    low, high = float(finite.min()), float(finite.max())
    span = high-low or 1
    pts = ' '.join(f'{10+i/max(1,len(x)-1)*(width-20):.2f},{8+(high-v)/span*(height-16):.2f}'
                   for i, v in enumerate(x) if np.isfinite(v))
    return f'<svg viewBox="0 0 {width} {height}" role="img"><title>数值范围 {number(low)} 到 {number(high)}</title><polyline fill="none" stroke="currentColor" stroke-width="1.2" points="{pts}"/></svg><small>纵轴范围 {number(low)} ～ {number(high)}（每通道独立缩放）</small>'


STYLE = '''body{font:15px/1.65 "Microsoft YaHei",Arial,sans-serif;color:#202833;background:#f5f7fa;margin:0}main{max-width:1280px;margin:auto;padding:28px}h1{font-size:24px}h2{font-size:20px;margin-top:32px}h3{font-size:17px}a{color:#245a98}table{border-collapse:collapse;width:100%;background:white}th,td{text-align:left;padding:9px 12px;border-bottom:1px solid #d9dee5;vertical-align:top}th{background:#e8edf3;position:sticky;top:0}small{color:#596777}input,select{padding:8px;margin:4px;font:inherit}section{margin:20px 0;background:white;padding:18px}details{margin:10px 0}summary{cursor:pointer;font-weight:600}.scroll{overflow:auto}.FAIL,.PLAN{color:#ad2436}.WARN,.REVIEW,.LABEL{color:#895717}.PASS{color:#25613b}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.trace{padding:8px 12px;border:1px solid #d9dee5}svg{width:100%;height:auto;color:#285c8d}.note{border-left:3px solid #8999ac;padding-left:14px}@media(max-width:800px){.grid{grid-template-columns:1fr}main{padding:14px}}'''


def page(title, body, script=''):
    return '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+STYLE+'</style></head><body><main>'+body+'</main>'+script+'</body></html>'


def write_review_pages(reviews, root, out, c):
    directory = out/'review_waveforms'
    directory.mkdir(exist_ok=True)
    rframe = pd.DataFrame(reviews)
    if rframe.empty:
        return
    for rel, group in rframe.groupby('relative_path'):
        source = root/rel
        if not source.is_file():
            warnings.warn(f'复核波形已跳过：源文件已不存在：{source}', RuntimeWarning)
            continue
        df = pd.read_csv(source)
        r = group.iloc[0]
        scene = '待确认' if pd.isna(r.scenario_id) else str(int(r.scenario_id))
        title = f'{r.subject_id}号人员 · 场景{scene} · {r.scenario_name}'
        body = f'<h1>{html.escape(title)}</h1><p>来源：{html.escape(rel)}；窗口{c.win_sec:g}秒，步长{c.step_sec:g}秒。</p><p class="note">横轴为所标窗口的样本折算时间（秒）；PPG单位counts，ACC单位g。每条曲线独立缩放，只用于查看形态，幅值请看纵轴范围。滤波沿用V2逐窗口双向0.5–4 Hz。图中周期不等于真实心率。</p>'
        for _, row in group.iterrows():
            a, b = round(row.start_sec*c.fs), round(row.end_sec*c.fs)
            seg = df.iloc[a:b]
            body += f'<section id="t{a}"><h2>{row.start_sec:g}～{row.end_sec:g}秒：{html.escape(row.selection_reason)}</h2><p>CSV第{a+2}～{b+1}行（含表头计数）；投票最佳通道 {html.escape(str(row.best_ppg_channel))}，票数={number(getattr(row,"best_ppg_vote_count",np.nan))}；ACF参考通道 {html.escape(str(getattr(row,"acf_reference_channel","")))}，最大ACF={number(row.best_ppg_acf)}，SMA={number(row.acc_sma_g)} g，PPG-ACC相关（ACF参考通道）={number(row.ppg_acc_max_abs_corr_lagged)}。</p><div class="grid">'
            for col in PPG:
                x = pd.to_numeric(seg[col], errors='coerce').to_numpy(float)
                filtered = bandpass(x, c.fs, c.ppg_low, c.ppg_high)
                body += f'<div class="trace"><h3>{col} 原始PPG（counts）</h3>'+svg_trace(x)+f'<h3>{col} 带通PPG（counts）</h3>'+svg_trace(filtered)+f'<p><small>横轴 {row.start_sec:g}～{row.end_sec:g}秒 · 来源 {html.escape(rel)}</small></p></div>'
            body += '</div><div class="grid">'
            for col in ACC:
                x = pd.to_numeric(seg[col], errors='coerce').to_numpy(float)*c.acc_g_per_count
                body += f'<div class="trace"><h3>{col}（g）</h3>'+svg_trace(x)+f'<p><small>横轴 {row.start_sec:g}～{row.end_sec:g}秒 · 来源 {html.escape(rel)}</small></p></div>'
            body += '</div><p>在 manual_review_template.csv 对应 session_id/start_sec 行填写人工标签。未填写表示未复核。</p></section>'
        filename = rel.replace('/', '__').removesuffix('.csv')+'.html'
        (directory/filename).write_text(page(title, body), encoding='utf-8')


def write_report(sdf, issues, dist, c, spec, out):
    sdf = sdf.assign(_person_order=pd.to_numeric(sdf.subject_id, errors='coerce')).sort_values(
        ['_person_order', 'scenario_id', 'relative_path'], na_position='last').drop(columns='_person_order')
    esc = lambda x: html.escape(str(x))
    failures = int((sdf.integrity_status=='FAIL').sum())
    plans = int((sdf.plan_status=='FAIL').sum())
    unknown = int(sdf.scenario_id.isna().sum())
    acc_unavailable = int((sdf.get('acc_unavailable_windows', pd.Series(0, index=sdf.index))>0).sum())
    body = f'<h1>811佩戴检测：数据检查与阈值标定</h1><p>检查{len(sdf)}份记录、{sdf.subject_id.nunique()}位人员。窗口{c.win_sec:g}秒，步长{c.step_sec:g}秒，采样率{c.fs:g} Hz，每份目标{c.target_duration:g}秒。</p><p><strong>完整性FAIL：{failures}份；时长未达标：{plans}份；场景待确认：{unknown}份。</strong>各类可重叠。完整性PASS只代表当前可检查项目通过，不证明所有40 ms帧都完整，也不证明场景执行正确。</p><p class="note">FAIL：格式或连续性问题；PLAN：时长问题；WARN：平线/触顶等硬件状态；REVIEW：已启用人工阈值触发；LABEL：场景待确认。走路造成的低ACF、未佩戴的平线和强光触顶都应结合场景保留。此报告不自动删除数据。</p><p><a href="qc_issues.csv">异常明细</a> · <a href="qc_summary.csv">文件指标汇总</a> · <a href="qc_windows.csv">逐窗口指标</a> · <a href="scenario_distributions.csv">按场景的分布</a> · <a href="manual_review_template.csv">人工复核表</a> · <a href="qc_config_used.json">本次配置</a> · <a href="window_review_report.csv">逐窗口复核清单</a> · <a href="scenario_review_thresholds.csv">候选范围及依据</a> · <a href="file_review_summary.csv">文件复核数量</a></p><h2>按人员与场景查记录</h2><input id="q" placeholder="搜索人员、场景、指标或数值"><select id="level"><option value="">所有记录</option><option value="problem">有检查提示</option><option value="FAIL">完整性FAIL</option><option value="PLAN">时长未达标</option><option value="LABEL">场景待确认</option><option value="WARN">硬件/信号WARN</option><option value="REVIEW">人工阈值REVIEW</option></select><div class="scroll"><table><thead><tr><th>人员/场景/文件</th><th>数据完整性</th><th>采集时长</th><th>具体检查提示：指标、实测值、依据</th><th>有效特征窗口</th><th>查看</th></tr></thead><tbody>'
    md = ['# 811佩戴检测数据QC报告', '', f'共{len(sdf)}份记录、{sdf.subject_id.nunique()}位人员；{c.win_sec:g}s窗口/{c.step_sec:g}s步长；目标{c.target_duration:g}s。',
          f'完整性FAIL {failures}份；时长不足{plans}份；场景待确认{unknown}份。', '',
          f'ACC依赖特征不可用涉及{acc_unavailable}份记录。三轴RAW全0不应解释为正常静止，PPG另行保留复核。', '',
          '时间范围均按样本索引/采样率折算；CSV行号含表头。秒级时间戳无法精确定位每个40ms帧。',
          'WARN/REVIEW不自动删除挑战场景；PLAN仅检查样本数时长，场景执行需人工确认。', '']
    for _, r in sdf.iterrows():
        selected = [i for i in issues if i['session_id']==r.session_id]
        flags = {i['severity'] for i in selected}
        desc = []
        for i in selected:
            value = number(i['observed'])
            times = f'；首次/代表位置 {number(i["start_sec"])}～{number(i["end_sec"])}s' if i['start_sec'] is not None else ''
            line = f'{i["severity"]}：{i["channel"]+" " if i["channel"] else ""}{metric_name(i["metric"])} = {value}；依据 {i["criterion"]}；{i["message"]}{times}'
            desc.append('<li class="'+i['severity']+'">'+esc(line)+'</li>')
        if not selected:
            desc = ['<li>已启用规则未检出异常；信号阈值尚待人工标定</li>']
        link = 'review_waveforms/'+r.relative_path.replace('/', '__').removesuffix('.csv')+'.html'
        has_review = (out/link).exists()
        scene = '待确认' if pd.isna(r.scenario_id) else str(int(r.scenario_id))
        body += f'<tr data-level="{esc(" ".join(flags))}"><td><strong>{esc(r.subject_id)}号 / 场景{scene}</strong><br>{esc(r.scenario_name)}<br><small>{esc(r.relative_path)}</small></td><td class="{r.integrity_status}">{r.integrity_status}</td><td>{number(r.duration_by_samples_sec)} s<br>{r.plan_status}（要求≥{c.target_duration:g}s）</td><td><ul>'+''.join(desc)+f'</ul></td><td>{int(r.valid_feature_windows)}/{int(r.total_windows)}<br>完整性排除{int(r.excluded_windows)}个<br>ACC特征不可用{number(r.get("acc_unavailable_windows",0))}个</td><td>'+ (f'<a href="{esc(link)}">代表窗口波形</a>' if has_review else '无有效特征窗口')+'</td></tr>'
        md += [f'## {r.subject_id}号人员 / 场景{scene} / {r.scenario_name}', '',
               f'文件：{r.relative_path}；完整性{r.integrity_status}；时长{number(r.duration_by_samples_sec)}s（{r.plan_status}）；有效窗口{int(r.valid_feature_windows)}/{int(r.total_windows)}。', '']
        for i in selected:
            md.append(f'- {i["severity"]}：{i["channel"]} {metric_name(i["metric"])} = {number(i["observed"])}；依据：{i["criterion"]}。{i["message"]}。处理：{i["action"]}。')
        if not selected:
            md.append('- 已启用规则未检出异常，信号阈值尚待人工标定。')
        md += ['', r.scenario_interpretation, '']
    body += '</tbody></table></div><h2>标定分布怎么用</h2><p>scenario_distributions.csv 对每个场景、每个指标输出P5/P10/P25/中位数/P75/P90/P95。每份记录的窗口总权重相同，较长的记录不会占更大权重；这些仍是重叠窗口，不能当作独立受试者。另输出“每份记录的中位数”的跨记录分位数。场景待确认的记录不进入场景分布。格式异常、跨缺口和异常秒的窗口不计算特征。ACC三轴全0持续达到平线复核时长的窗口，其ACC/PPG-ACC特征不可用，不进入这些指标的标定；PPG保留。硬件受限和有效运动伪影保留。</p><p>分位数是当前采集文件的观察范围，不能自动等同最终QC阈值。先填写人工复核表，再按人员划分标定集/验证集，比较误报与漏报。可修改配置qc中的工程门限，以及review_rules中的low/high；null表示未启用。复核规则仅输出REVIEW，不删除。</p><h2>当前局限</h2><p>1～16场景名沿用V2定义，编号并不证明实际松紧、温度或摘戴事件已执行。场景身份以本次文件名或登记表为准，实际执行仍需人工核实。temp未作为有效皮肤温度检查。没有frame_cnt或毫秒时间戳，不能保证每个采样点完整。当前信号特征沿用V2逐窗口双向滤波，端侧滤波、状态缓存与时间对齐需另行核对。</p>'
    body = body.replace('<h2>按人员与场景查记录</h2>',
                        f'<p><strong>ACC依赖特征不可用：涉及{acc_unavailable}份记录。</strong>三轴RAW全0段未用于运动阈值标定，PPG单独保留复核。</p><h2>按人员与场景查记录</h2>')
    script = '''<script>function filter(){const q=document.querySelector('#q').value.toLowerCase(), l=document.querySelector('#level').value;for(const row of document.querySelectorAll('tbody tr')){const flags=row.dataset.level;row.hidden=!(row.textContent.toLowerCase().includes(q)&&(!l||(l==='problem'?flags.length>0:flags.split(' ').includes(l))));}}document.querySelector('#q').addEventListener('input',filter);document.querySelector('#level').addEventListener('change',filter);</script>'''
    (out/'qc_report.html').write_text(page('811数据QC报告', body, script), encoding='utf-8')
    (out/'qc_report.md').write_text('\n'.join(md), encoding='utf-8')


# Scenario candidates are review prompts, never automatic keep/drop decisions.
STATIC_SCENARIOS = [1, 2, 3, 7, 8, 11, 12, 13, 14, 15, 16]
PPG_REVIEW_SUFFIXES = ['acf', 'acf_freq_hz', 'band_power_ratio', 'ac_rms_counts',
                      'baseline_median_counts', 'robust_span_p95_p05', 'ac_over_abs_baseline', 'skew']


def review_rule_mask(w, rule):
    key = rule['metric']
    if key not in w:
        raise ValueError(f'复核规则metric不存在: {key}')
    v = pd.to_numeric(w[key], errors='coerce')
    mask = pd.Series(False, index=w.index)
    if rule.get('low') is not None:
        mask |= v < rule['low']
    if rule.get('high') is not None:
        mask |= v > rule['high']
    mask &= np.isfinite(v)
    if rule.get('scenarios'):
        mask &= w.scenario_id.isin(rule['scenarios'])
    if 'feature_valid' in w:
        mask &= w.feature_valid.fillna(False).astype(bool)
    condition = rule.get('condition')
    if condition:
        if condition['metric'] not in w:
            raise ValueError(f'条件指标不存在: {condition["metric"]}')
        mask &= pd.to_numeric(w[condition['metric']], errors='coerce') >= condition['low']
    return mask


def derive_scenario_rules(w, spec):
    """Equal-recording P01/P99 descriptive bounds; no ground-truth inference."""
    import copy
    result = copy.deepcopy(spec)
    old_rules = {r['metric']: r for r in spec['review_rules'] if r.get('category') != '统计尾部'}
    sma = old_rules.get('acc_sma_g', {}).get('high')
    jerk = old_rules.get('acc_jerk_rms_g_s', {}).get('high')
    rules = [
        dict(metric='acc_sma_g', low=None, high=sma if sma is not None else .02584,
             scenarios=STATIC_SCENARIOS, label='静止场景运动量偏高', category='场景符合性',
             basis='沿用原静止佩戴候选值，扩大到静止场景；需验证场景间差异'),
        dict(metric='acc_jerk_rms_g_s', low=None, high=jerk if jerk is not None else .4,
             scenarios=STATIC_SCENARIOS, label='静止场景加速度突变偏高', category='场景符合性',
             basis='沿用原静止佩戴候选值，扩大到静止场景；需检查尖峰/噪声/动作'),
        dict(metric='acc_norm_median_g', low=.95, high=1.05, scenarios=STATIC_SCENARIOS,
             label='静止场景合成加速度偏离1g参考', category='场景符合性',
             basis='工程候选±5%，覆盖当前静止观测约0.979～1.022g；非硬件认证容差，也不是运动分类器'),
        dict(metric='best_ppg_acf', low=old_rules.get('best_ppg_acf', {}).get('low') or .5,
             high=None, scenarios=[1, 2, 3], label='常规静止佩戴各通道周期性均偏低',
             category='场景符合性', basis='沿用常规静止佩戴候选下限，未佩戴场景不要求脉搏'),
    ]
    # Preserve additional user-enabled rules rather than silently discarding them.
    selected = {r['metric'] for r in rules}
    rules.extend(copy.deepcopy(r) for r in spec['review_rules']
                 if not r.get('candidate_origin') and r['metric'] not in selected
                 and (r.get('low') is not None or r.get('high') is not None))
    good = w[w.feature_valid.fillna(False)].copy()
    extra = ['green_pair_bandpass_corr_abs', 'red_pair_bandpass_corr_abs',
             'ir_pair_bandpass_corr_abs', 'ppg_acc_max_abs_corr_lagged']
    for sid, group in good[good.scenario_id.notna()].groupby('scenario_id'):
        sid = int(sid)
        if sid not in SCENARIOS:
            continue
        metrics = [ch+'_'+suffix for ch in PPG for suffix in PPG_REVIEW_SUFFIXES] + extra
        if sid not in STATIC_SCENARIOS:
            metrics += ['acc_sma_g', 'acc_jerk_rms_g_s', 'acc_norm_median_g']
        for metric in metrics:
            if metric not in group:
                continue
            reference = group.replace({metric: {np.inf: np.nan, -np.inf: np.nan}}).dropna(subset=[metric])
            condition = None
            if metric.endswith('_acf_freq_hz'):
                condition = dict(metric=metric.removesuffix('_acf_freq_hz')+'_acf', low=spec['qc']['acf_usable'])
                reference = reference[reference[condition['metric']] >= condition['low']]
            subjects = int(reference.subject_id.nunique())
            sessions = int(reference.session_id.nunique())
            low = high = None
            note = '同场景各记录等权P01/P99；只表示分布尾部，不能判定坏数据或佩戴状态'
            if subjects >= 3 and len(reference) >= 50:
                weights = 1/reference.groupby('session_id')[metric].transform('count')
                low, high = weighted_quantile(reference[metric], weights, [.01, .99])
                if low == high:
                    low = high = None
                    note += '；分布退化，暂不启用'
            else:
                note += '；有效人员不足3人或有效窗口不足50个，暂不启用'
            rule = dict(metric=metric, low=low, high=high, scenarios=[sid],
                        label=f'场景{sid} {metric}位于同场景参考分布尾部', category='统计尾部',
                        basis=note, reference_subjects=subjects, reference_sessions=sessions,
                        reference_windows=len(reference))
            if condition:
                rule['condition'] = condition
                rule['basis'] += '；频率仅在该通道ACF达到usable门限时比较，并非心率判定'
            rules.append(rule)
    for r in rules:
        r.setdefault('candidate_origin', 'scenario_review_v1')
    result['review_rules'] = rules
    result['metadata'] = dict(status='SCENARIO_REVIEW_CANDIDATES_NOT_VALIDATED',
        note='用于人工检查场景一致性和分布尾部；没有人工真值，不提供误报率/准确率，不自动删除。',
        candidate_method='各场景、各通道、记录等权P01/P99；静止ACC使用独立工程候选范围；多规则并集比例不是2%。',
        norm_range='0.95～1.05g是初步±5%工程参考，需结合传感器校准，不是从运动标签训练得到。',
        reference_files=int(w.session_id.nunique()), reference_subjects=int(w.subject_id.nunique()),
        reference_windows=len(w), record_acceptance='未设整段拒收比例',
        refresh='候选范围固定保存；新数据运行普通QC不会自动重新学习。显式--derive-scenario-thresholds才重估。')
    return result


def consecutive_hit_groups(w, indices, c, spec):
    """Union of ordinary rule hits; missing/invalid/normal windows break a run."""
    policy = spec['review_persistence']
    selected = w.loc[w.index.isin(indices) & w.feature_valid.fillna(False)]
    groups = []
    for _, g in selected.groupby('session_id', sort=False):
        g = g.sort_values('start_sec')
        breaks = ~np.isclose(g.start_sec.diff().to_numpy(), c.step_sec, atol=1e-8, rtol=0)
        for _, run in g.groupby(np.cumsum(breaks)):
            span = float(run.end_sec.iloc[-1] - run.end_sec.iloc[0])
            if not policy['enabled'] or span + 1e-8 >= policy['min_span_sec']:
                groups.append(run.index.tolist())
    return groups


def write_window_review_queue(w, root, out, c, spec):
    """Current triggered windows with source locations and diagnostic details."""
    out, root = Path(out), Path(root).resolve()
    columns = ['复核优先级', '复核类型', 'subject_id', 'scenario_id', 'scenario_name', 'session_id',
               'relative_path', 'start_sec', 'end_sec', '原始CSV起始行', '原始CSV结束行',
               '相邻复核窗口组', '触发指标数', '触发指标', '触发详情', '判读提示',
               '普通阈值事件', '连续判定跨度秒', 'best_ppg_channel', 'best_ppg_vote_count',
               'acf_reference_channel', '当前触发', '处理参数']
    queue_path = out/'window_review_report.csv'
    if w.empty:
        # Existing outputs are backed up by the caller before a report refresh.
        pd.DataFrame(columns=columns).to_csv(queue_path, index=False, encoding='utf-8-sig')
        return pd.DataFrame(columns=columns)
    hits = {}; categories = {}; metric_keys = {}
    def add(idx, metric, detail, category):
        hits.setdefault(idx, []).append(detail)
        categories.setdefault(idx, set()).add(category)
        metric_keys.setdefault(idx, set()).add(metric)
    thresholds = []
    threshold_indices = []
    for rule in spec['review_rules']:
        cond = rule.get('condition')
        condition_text = f'{cond["metric"]}>={cond["low"]:g}' if cond else ''
        mask = review_rule_mask(w, rule) if rule.get('low') is not None or rule.get('high') is not None else pd.Series(False, index=w.index)
        threshold_indices.append(set(w.index[mask]))
        thresholds.append(dict(指标=rule['metric'], 场景=','.join(map(str,rule.get('scenarios',[]))) or '所有',
            下限=rule.get('low'), 上限=rule.get('high'), 条件=condition_text,
            类型=rule.get('category','场景符合性'), 依据=rule.get('basis','手工配置候选'),
            参考人数=rule.get('reference_subjects'), 参考记录数=rule.get('reference_sessions'),
            参考窗口数=rule.get('reference_windows'), 触发窗口数=int(mask.sum()),
            状态='启用候选' if rule.get('low') is not None or rule.get('high') is not None else '暂不启用'))
        key = rule['metric']
        for idx in w.index[mask]:
            value = w.at[idx,key]
            bound = f'< {rule["low"]:.8g}' if rule.get('low') is not None and value < rule['low'] else f'> {rule["high"]:.8g}'
            detail = f'{key}={value:.8g} {bound}' + (f'（{condition_text}）' if condition_text else '')
            add(idx,key,detail,rule.get('category','场景符合性'))
    ordinary_groups = consecutive_hit_groups(w, hits, c, spec)
    accepted = {idx for group in ordinary_groups for idx in group}
    for row, indices in zip(thresholds, threshold_indices):
        row['持续筛选后命中窗口数'] = len(indices & accepted)
        row['计数说明'] = '触发窗口数为单窗命中数；持续筛选为任意规则并集连续达标后保留'
    pd.DataFrame(thresholds).to_csv(out/'scenario_review_thresholds.csv',index=False,encoding='utf-8-sig')
    ordinary_info = {}
    for seq, group in enumerate(ordinary_groups, 1):
        span = float(w.loc[group[-1], 'end_sec'] - w.loc[group[0], 'end_sec'])
        for idx in group:
            ordinary_info[idx] = (f'ordinary_{seq}', span)
    hits = {idx: value for idx, value in hits.items() if idx in accepted}
    categories = {idx: value for idx, value in categories.items() if idx in accepted}
    metric_keys = {idx: value for idx, value in metric_keys.items() if idx in accepted}
    for idx in w.index[~w.feature_valid.fillna(False)]:
        add(idx,'feature_valid','采集完整性异常，未计算特征','采集/硬件')
    for idx in w.index[~w.acc_feature_valid.fillna(False) & w.feature_valid.fillna(False)]:
        add(idx,'acc_feature_valid','ACC特征不可用，核对全零/采集链路','采集/硬件')
    for _, group in w.groupby('session_id', sort=False):
        path = (root/str(group.iloc[0].relative_path)).resolve()
        if not path.is_relative_to(root):
            raise ValueError('原始文件路径越界')
        try:
            raw = pd.read_csv(path)
        except (OSError, ValueError, pd.errors.ParserError):
            for idx in group.index:
                add(idx, 'source_read_failure', '源文件无法读取，不能确认原始硬件事件', '采集/硬件')
            continue
        for event in raw_hardware_events(raw, c, spec, group.iloc[0].scenario_id):
            if event['start_sec'] is None or event['end_sec'] is None:
                continue  # File-level unavailable-check notices stay in the event report.
            overlap = (group.start_sec < event['end_sec']) & (group.end_sec > event['start_sec'])
            for idx in group.index[overlap]:
                add(idx, event['channel']+':'+event['kind'],
                    f'{event["channel"]} {event["kind"]} {event["start_sec"]:g}～{event["end_sec"]:g}s；{event["criterion"]}', '采集/硬件')
    rows=[]
    processing = json.dumps({k:getattr(c,k) for k in ['fs','win_sec','ppg_low','ppg_high','acc_g_per_count']},sort_keys=True)
    for idx in sorted(hits):
        r=w.loc[idx]; rel=str(r.relative_path); path=(root/rel).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f'原始文件路径越界：{rel}')
        cats=categories[idx]
        rank='1_采集或硬件' if '采集/硬件' in cats else ('2_场景符合性' if '场景符合性' in cats else '3_统计尾部')
        record={k:r.get(k,'') for k in ['subject_id','scenario_id','scenario_name','session_id','relative_path','start_sec','end_sec']}
        hint='候选提示不等于坏数据；静止检查需结合动作，PPG尾部需结合佩戴/光照/温度；运动伪影可能是有效场景。'
        if not path.is_file():
            hint='源文件缺失，请恢复原文件或重跑QC，不能对照其他文件作决定。'
        record.update({'复核优先级':rank,'复核类型':'；'.join(sorted(cats)),
            'best_ppg_channel':r.get('best_ppg_channel',''),
            'best_ppg_vote_count':r.get('best_ppg_vote_count',np.nan),
            'acf_reference_channel':r.get('acf_reference_channel',''),
            '普通阈值事件':ordinary_info.get(idx, ('', ''))[0],
            '连续判定跨度秒':ordinary_info.get(idx, ('', ''))[1],
            '原始CSV起始行':round(r.start_sec*c.fs)+2,'原始CSV结束行':round(r.end_sec*c.fs)+1,
            '相邻复核窗口组':'','触发指标数':len(metric_keys[idx]),'触发指标':'; '.join(sorted(metric_keys[idx])),
            '触发详情':' | '.join(hits[idx]),'判读提示':hint,'当前触发':True,
            '处理参数':processing})
        rows.append(record)
    result=pd.DataFrame(rows,columns=columns)
    if not result.empty:
        for session,group in result[result['当前触发']==True].groupby('session_id'):
            prev=None; seq=0
            for idx,r in group.sort_values('start_sec').iterrows():
                if prev is None or float(r.start_sec)>prev+c.step_sec+1e-8:
                    seq+=1
                result.at[idx,'相邻复核窗口组']=f'{session}__{seq}'
                prev=float(r.start_sec)
        result=result.sort_values(['复核优先级','session_id','start_sec'],kind='stable')
    result.to_csv(queue_path,index=False,encoding='utf-8-sig')
    counts=[]
    active=result[result['当前触发']==True] if not result.empty else result
    for session,g in w.groupby('session_id',sort=False):
        flagged=active[active.session_id==session]
        counts.append(dict(session_id=session,subject_id=str(g.iloc[0].subject_id),
            scenario_id=g.iloc[0].scenario_id,scenario_name=g.iloc[0].scenario_name,
            总窗口数=len(g),需复核窗口数=len(flagged),需复核窗口占比=len(flagged)/len(g),
            场景符合性窗口数=int(flagged['复核类型'].str.contains('场景符合性',regex=False).sum()),
            统计尾部窗口数=int(flagged['复核类型'].str.contains('统计尾部',regex=False).sum()),
            说明='类别可重叠；比例不是坏数据率或异常时间比例，不自动判整段拒收'))
    pd.DataFrame(counts).to_csv(out/'file_review_summary.csv',index=False,encoding='utf-8-sig')
    snapshot = dict(spec, hardware=HARDWARE)
    snapshot['metadata'] = dict(spec.get('metadata', {}), purpose='window_review_report.csv的候选配置；旧qc_config_used.json仍对应原QC报告')
    (out/'review_queue_config_used.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


def backup_review_files(out, config=None):
    from datetime import datetime, timezone
    import shutil
    out = Path(out)
    backup = out/'review_backups'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup.mkdir(parents=True, exist_ok=True)
    names = ['window_review_report.csv', 'qc_problem_report.csv', 'qc_report.md', 'qc_windows.csv', 'manual_review_template.csv', 'qc_config_used.json',
             'scenario_review_thresholds.csv', 'file_review_summary.csv', 'review_queue_config_used.json', 'qc_run_config.json', 'qc_summary.csv', 'qc_issues.csv']
    for name in names:
        if (out/name).exists():
            shutil.copy2(out/name, backup/name)
    if config and Path(config).exists():
        shutil.copy2(config, backup/'qc_thresholds_5s1s.json')
    return backup


def ensure_outputs_writable(out, full=False):
    """Fail before computation or partial publishing when Excel holds CSV files."""
    names = ['qc_windows.csv', 'manual_review_template.csv', 'qc_config_used.json', 'window_review_report.csv', 'scenario_review_thresholds.csv',
             'file_review_summary.csv', 'review_queue_config_used.json', 'qc_problem_report.csv', 'qc_report.md', 'qc_run_config.json', 'qc_summary.csv', 'qc_issues.csv']
    if full:
        names += ['qc_summary.csv', 'qc_windows.csv', 'qc_issues.csv', 'manual_review_template.csv',
                  'scenario_distributions.csv', 'qc_config_used.json', 'qc_report.html']
    for name in names:
        path = Path(out)/name
        if path.exists():
            try:
                with path.open('r+b'):
                    pass
            except PermissionError as exc:
                raise PermissionError(f'输出文件被占用或不可写，请关闭Excel/WPS中的 {path} 后重试；尚未开始写入报告。') from exc


def temperature_hardware_events(df, c, spec, scenario_id):
    """Scenario-specific raw temperature checks; independent of 5 s windows."""
    rule = spec['temperature_check']
    if not rule['enabled']:
        return []
    action = '采集或硬件问题：核对传感器温度输出配置；时间按样本数/fs估计，原始数据保留供复核'
    def event(kind, observed, criterion, start=None, end=None):
        return dict(kind=kind, channel='temp', start_sec=start, end_sec=end,
                    duration=(end-start) if start is not None and end is not None else '',
                    observed=observed, criterion=criterion, note=action)
    if scenario_id is None or pd.isna(scenario_id) or scenario_id not in SCENARIOS:
        return [event('温度检查未执行（场景待确认）', '场景未确认，不能选择温度配置规则', '先确认场景编号1～16')]
    sid = int(scenario_id)
    if 'temp' not in df:
        return [event('温度检查未执行（缺少temp列）', 'CSV缺少temp列', 'CSV包含可读取的temp列')]
    x = pd.to_numeric(df['temp'], errors='coerce').to_numpy(float)
    n = len(x)
    if not n:
        return [event('温度检查未执行（没有数据）', '0行', '至少一个温度样本')]
    result = []
    for a, b in runs(~np.isfinite(x)):
        result.append(event('温度数据无效', 'temp为空、非数值或非有限值', 'temp为有限数值', a/c.fs, b/c.fs))
    expected_zero = sid in rule['zero_expected_scenarios']
    if expected_zero:
        # A single nonzero sample violates the expected sensor configuration.
        for a, b in runs(np.isfinite(x) & (x != 0)):
            result.append(event(f'温度配置异常：场景{sid}出现非零值',
                                f'temp范围{number(float(x[a:b].min()))}～{number(float(x[a:b].max()))}；非零样本{b-a}个',
                                f'场景{sid}全部temp应为0；任意非零样本均提示', a/c.fs, b/c.fs))
        return result
    if 'timestamp' not in df:
        result.append(event('温度持续性检查未执行（缺少timestamp列）', '无法核对连续段的时间断点', '温度持续性检查需要timestamp列'))
        return result
    ts = pd.to_numeric(df.timestamp, errors='coerce').to_numpy(float)
    valid_time = np.isfinite(ts) & (ts == np.floor(ts))
    links = valid_time[1:] & valid_time[:-1] & (np.diff(ts) >= 0) & (np.diff(ts) <= 1)
    boundaries = np.r_[0, np.flatnonzero(~links)+1, n]
    minimum = rule['zero_run_min_sec']
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        for a, b in runs((np.isfinite(x[left:right]) & (x[left:right] == 0)) & valid_time[left:right]):
            a, b = int(a+left), int(b+left)
            if (b-a)/c.fs + 1e-8 >= minimum:
                result.append(event('温度配置异常：非预期连续0值', f'temp连续为0；{b-a}个样本，按采样率估时{(b-a)/c.fs:g}s',
                                    f'场景{sid}不在预期全零场景{rule["zero_expected_scenarios"]}；连续0值 >= {minimum:g}s', a/c.fs, b/c.fs))
    return result


def record_temperature_issues(df, ident, c, spec, issues):
    events = temperature_hardware_events(df, c, spec, ident.get('scenario_id'))
    for event in events:
        a, b = event['start_sec'], event['end_sec']
        add_issue(issues, ident, 'WARN', 'temperature_sensor_config', event['observed'], event['criterion'],
                  event['kind'], event['note'], channel='temp', scope='sample' if a is not None else 'file',
                  start=a, end=b, first=round(a*c.fs)+2 if a is not None else None,
                  last=round(b*c.fs)+1 if b is not None else None)
    return len(events)


def raw_hardware_events(df, c, spec, scenario_id=None):
    """All exact constant/rail runs, never joined across timestamp discontinuities."""
    h = spec['hardware_events']
    temperature_events = temperature_hardware_events(df, c, spec, scenario_id)
    n = len(df)
    if not n or not set(REQUIRED).issubset(df):
        return temperature_events
    df = df[REQUIRED].apply(pd.to_numeric, errors='coerce')
    ts = df.timestamp.to_numpy(float)
    valid_time = np.isfinite(ts) & (ts == np.floor(ts))
    # Abnormal full seconds cannot support a sample-count duration estimate.
    values, counts = np.unique(ts[valid_time], return_counts=True)
    bad_seconds = values[1:-1][np.abs(counts[1:-1]-c.fs) > c.second_count_tol]
    valid_time &= ~np.isin(ts, bad_seconds)
    linked = valid_time[1:] & valid_time[:-1] & (np.diff(ts) >= 0) & (np.diff(ts) <= 1)
    boundaries = np.r_[0, np.flatnonzero(~linked)+1, n]
    result = []
    family_masks = {'PPG': np.zeros(n, bool), 'ACC': np.zeros(n, bool)}

    def emit(mask, kind, channel, minimum, criterion, family, constant=None):
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            for a, b in runs(np.asarray(mask[left:right]) & valid_time[left:right]):
                a, b = int(a+left), int(b+left)
                duration = (b-a)/c.fs
                if duration + 1e-8 < minimum:
                    continue
                family_masks[family][a:b] = True
                if constant is not None:
                    value = np.asarray(constant[a]).reshape(-1)
                    observed = '固定原始值=' + ','.join(number(v) for v in value)
                    event_kind = kind + ('（全零）' if np.all(value == 0) else '（固定值）')
                else:
                    x = df[channel].iloc[a:b].to_numpy(float) if channel in df else np.array([])
                    observed = f'原始值范围{number(np.min(x))}～{number(np.max(x))}' if len(x) else ''
                    event_kind = kind
                result.append(dict(kind=event_kind, channel=channel, start_sec=a/c.fs,
                                   end_sec=b/c.fs, duration=duration, criterion=criterion, observed=observed))

    def flat(x, channel, family, minimum):
        x = np.asarray(x)
        finite = np.all(np.isfinite(x), axis=1) if x.ndim == 2 else np.isfinite(x)
        eq = np.all(x[1:] == x[:-1], axis=1) if x.ndim == 2 else x[1:] == x[:-1]
        joins = eq & linked & finite[1:] & finite[:-1]
        cuts = np.r_[0, np.flatnonzero(~joins)+1, n]
        for a, b in zip(cuts[:-1], cuts[1:]):
            if finite[a] and valid_time[a] and (b-a)/c.fs + 1e-8 >= minimum:
                # Each value run must remain separate even when neighboring runs qualify.
                mask = np.zeros(n, bool); mask[a:b] = True
                emit(mask, '平线', channel, minimum, f'连续完全同值 >= {minimum:g}s', family, x)

    for ch in PPG:
        x = df[ch].to_numpy(float)
        flat(x, ch, 'PPG', h['ppg_flatline_min_sec'])
        margin = (c.ppg_max-c.ppg_min)*c.rail_margin_fraction
        finite = np.isfinite(x) & (x >= c.ppg_min) & (x <= c.ppg_max)
        emit(finite & ((x == c.ppg_min) | (x == c.ppg_max)), 'PPG数字触顶', ch,
             h['ppg_rail_min_sec'], f'等于{c.ppg_min}或{c.ppg_max}；至少{h["ppg_rail_min_sec"]:g}s', 'PPG')
        emit(finite & ((x <= c.ppg_min+margin) | (x >= c.ppg_max-margin)), 'PPG近数字边界', ch,
             h['ppg_rail_min_sec'], f'距数字边界 <= 全量程×{c.rail_margin_fraction:g}；至少{h["ppg_rail_min_sec"]:g}s', 'PPG')
    for ch in ACC:
        x = df[ch].to_numpy(float)
        flat(x, ch, 'ACC', h['acc_flatline_min_sec'])
        emit(np.isfinite(x) & (np.abs(x*c.acc_g_per_count) >= c.acc_full_scale_g*c.acc_near_fs_fraction),
             'ACC近量程', ch, h['acc_near_fullscale_min_sec'],
             f'绝对值 >= {c.acc_full_scale_g*c.acc_near_fs_fraction:g}g；至少{h["acc_near_fullscale_min_sec"]:g}s', 'ACC')
    flat(df[ACC].to_numpy(float), 'accX/accY/accZ', 'ACC', h['acc_flatline_min_sec'])
    overlap = family_masks['PPG'] & family_masks['ACC']
    original = list(result)
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        for a, b in runs(overlap[left:right]):
            a, b = a+left, b+left
            if (b-a)/c.fs + 1e-8 < h['simultaneous_min_sec']:
                continue
            participants = sorted({f'{e["channel"]}:{e["kind"]}' for e in original
                                   if e['start_sec'] < b/c.fs and e['end_sec'] > a/c.fs})
            result.append(dict(kind='PPG与ACC同时出现硬件状态提示', channel='；'.join(participants),
                               start_sec=a/c.fs, end_sec=b/c.fs, duration=(b-a)/c.fs,
                               criterion=f'PPG至少一路与ACC至少一轴事件重叠 >= {h["simultaneous_min_sec"]:g}s',
                               observed='重叠区间；不代表全部通道同时异常'))
    return result + temperature_events


def save_event_problem_report(result, out, c, spec):
    """Preserve event semantics and add sample-based CSV source locations."""
    original_columns = ['subject_id','scenario_id','scenario_name','session_id','relative_path',
        '问题说明','时间定位类型','时间范围说明','建议处理','复核优先级','问题类别','通道或指标',
        'start_sec','end_sec','CSV起始行','CSV结束行','原始文件行号说明',
        '连续判定跨度秒','关联窗口数','原始事件持续秒','波形覆盖秒','实测值或触发详情','判断依据','说明',
        '窗口最佳通道统计','当前触发']
    result = result.copy()
    for col in original_columns:
        if col not in result:
            result[col] = pd.Series('', index=result.index, dtype=object)
    for col in ['CSV起始行','CSV结束行']:
        result[col] = pd.Series('', index=result.index, dtype=object)
    for idx, row in result.iterrows():
        a, b = pd.to_numeric(row.start_sec, errors='coerce'), pd.to_numeric(row.end_sec, errors='coerce')
        has_a, has_b = pd.notna(a), pd.notna(b)
        first = round(float(a)*c.fs)+2 if has_a else ''
        last = round(float(b)*c.fs)+1 if has_b else ''
        result.at[idx,'CSV起始行'] = first
        result.at[idx,'CSV结束行'] = last
        if has_a and has_b:
            note = f'原始CSV第{first}～{last}行（含首尾，第1行为表头）'
            if row['问题类别'] in ('普通阈值持续触发', 'ACC特征不可用') or str(row['问题类别']).endswith(':excluded_feature_windows'):
                note += '；这是窗口合并覆盖范围，不表示每一行都异常'
            scope = '原始采样点事件或窗口组范围'
        elif has_a:
            note = f'原始CSV第{first}行是首次/代表位置；结束行未知，其他位置查看实测详情'
            scope = '首次异常代表位置'
        else:
            note = '整份文件提示，无具体异常行，不填0'
            scope = '整份文件提示'
        result.at[idx,'原始文件行号说明'] = note
        if pd.isna(row['时间定位类型']) or str(row['时间定位类型']) == '':
            result.at[idx,'时间定位类型'] = scope
        if pd.isna(row['建议处理']) or str(row['建议处理']) == '':
            result.at[idx,'建议处理'] = row['说明']
    for col in ['CSV起始行','CSV结束行']:
        result[col] = pd.array(pd.to_numeric(result[col], errors='coerce'), dtype='Int64')
    result.reindex(columns=original_columns).to_csv(Path(out)/'qc_problem_report.csv', index=False, encoding='utf-8-sig')
    # This is a complete --config input, including runtime window overrides.
    snapshot = dict(spec)
    snapshot['metadata'] = dict(spec.get('metadata', {}), report_format='event_with_source_rows',
                                usage='完整运行配置，可直接传给--config；原始数据目录需另行指定')
    (Path(out)/'qc_run_config.json').write_text(json.dumps(snapshot, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return result


def write_problem_report(sdf, issues, queue, root, out, c, spec):
    """Current event report with device-specific checks and source rows."""
    rows = []
    root, out = Path(root).resolve(), Path(out)
    fields = ['subject_id', 'scenario_id', 'scenario_name', 'session_id', 'relative_path']
    for _, record in sdf.iterrows():
        ident = {key: record.get(key, '') for key in fields}
        path = (root/str(record.relative_path)).resolve()
        if not path.is_relative_to(root):
            raise ValueError('原始路径越界')
        def add(kind, channel='', start='', end='', observed='', criterion='', span='', count='', duration='', note='', priority='1_采集或硬件'):
            rows.append(dict(**ident, 复核优先级=priority, 问题类别=kind, 通道或指标=channel, start_sec=start, end_sec=end,
                连续判定跨度秒=span, 关联窗口数=count, 原始事件持续秒=duration,
                波形覆盖秒=(float(end)-float(start)) if start != '' and end != '' else '',
                实测值或触发详情=observed, 判断依据=criterion, 说明=note,
                当前触发=True))
        file_issues = [i for i in issues if str(i.get('session_id')) == str(record.session_id)]
        replaced = {'longest_exact_flatline_sec', 'acc_all_axes_flatline_max_run_sec',
                    'exact_rail_sample_count', 'near_rail_sample_count', 'acc_axis_abs_max_g', 'temperature_sensor_config'}
        for issue in file_issues:
            if issue['severity'] == 'REVIEW' or issue['metric'] in replaced:
                continue
            start, end = issue.get('start_sec'), issue.get('end_sec')
            start = float(start) if pd.notna(start) else ''
            end = float(end) if pd.notna(end) else ''
            channel = issue.get('channel', '')
            channel = '' if channel is None or pd.isna(channel) else channel
            add(issue['severity']+':'+issue['metric'], channel, start, end,
                str(issue.get('observed','')), str(issue.get('criterion','')),
                note=str(issue.get('message',''))+'；'+str(issue.get('action',''))+
                     '；该定位可能是首次/代表位置，覆盖范围不等于连续故障时长')
        try:
            raw = pd.read_csv(path)
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            add('源文件无法读取', observed=str(exc), note='无法进行原始事件检查；不能视为正常')
            raw = pd.DataFrame()
        else:
            missing = sorted(set(REQUIRED)-set(raw))
            if (missing or raw.empty) and not any(i['metric']=='required_columns_or_rows' for i in file_issues):
                add('缺少必要字段或数据', observed=','.join(missing) if missing else '0行',
                    note='原始硬件事件无法完整检查；重新运行完整QC，不能视为正常')
        for event in raw_hardware_events(raw, c, spec, record.scenario_id):
            add(event['kind'], event['channel'], event['start_sec'] if event['start_sec'] is not None else '',
                event['end_sec'] if event['end_sec'] is not None else '',
                event['observed'], event['criterion'], duration=event['duration'],
                note=event.get('note', '按行号/fs定位、按样本数估时；时间断点已分割。平线/饱和需结合场景，不自动拒收；单轴恒定不等于ACC全坏。'))
        if not queue.empty and '普通阈值事件' in queue:
            unavailable = queue[(queue['当前触发'] == True) & (queue.session_id == record.session_id)
                                & queue['触发指标'].str.split('; ').apply(lambda values: 'acc_feature_valid' in values)].sort_values('start_sec')
            if not unavailable.empty:
                breaks = ~np.isclose(unavailable.start_sec.diff().to_numpy(), c.step_sec, atol=1e-8, rtol=0)
                for _, g in unavailable.groupby(np.cumsum(breaks)):
                    add('ACC特征不可用', 'acc_feature_valid', float(g.start_sec.min()), float(g.end_sec.max()),
                        '窗口ACC及PPG-ACC特征未使用', f'窗口内三轴全零达到qc.flatline_warn_sec={c.flatline_warn_sec:g}s',
                        count=len(g), note='窗口覆盖范围，不是精确全零持续时间；PPG可单独保留。')
            active = queue[(queue['当前触发'] == True) & (queue.session_id == record.session_id)
                           & queue['普通阈值事件'].fillna('').ne('')]
            for _, g in active.groupby('普通阈值事件', sort=False):
                g = g.sort_values('start_sec')
                # Summarize ordinary evidence without giant Excel cells or mixing hardware triggers.
                evidence = {}
                for value in g['触发详情']:
                    for part in value.split(' | '):
                        match = re.match(r'^([^=]+)=([-+0-9.eE]+) (.*)$', part)
                        if match:
                            metric, measured, bound = match.groups()
                            evidence.setdefault((metric, bound), []).append(float(measured))
                detail = ' | '.join(f'{metric}: 命中值范围{min(vals):.8g}～{max(vals):.8g}；条件{bound}；命中{len(vals)}次'
                                    for (metric,bound),vals in sorted(evidence.items()))
                metrics = '; '.join(sorted({metric for metric,_ in evidence}))
                add('普通阈值持续触发', metrics, float(g.start_sec.min()), float(g.end_sec.max()), detail,
                    f'任意规则连续命中；门槛启用={spec["review_persistence"]["enabled"]}；判定跨度 >= {spec["review_persistence"]["min_span_sec"]:g}s',
                    span=float(g.end_sec.iloc[-1]-g.end_sec.iloc[0]), count=len(g),
                    priority='2_普通阈值持续触发', note='覆盖范围不是每秒都异常；达到门槛后回溯列出整个连续组；不自动拒收。')
                if 'best_ppg_channel' in g:
                    counts = g['best_ppg_channel'].replace('', '无可用投票').value_counts()
                    rows[-1]['窗口最佳通道统计'] = ' | '.join(f'[{channels}]: {count}个窗口' for channels,count in counts.items())
    columns = fields + ['复核优先级','问题类别','通道或指标','start_sec','end_sec',
        '连续判定跨度秒','关联窗口数','原始事件持续秒','波形覆盖秒','实测值或触发详情','判断依据','说明',
        '窗口最佳通道统计','当前触发']
    result = pd.DataFrame(rows, columns=columns)
    # Keep original event intervals and explain their source positions.
    for idx, event in result.iterrows():
        a, b = event.start_sec, event.end_sec
        has_a = pd.notna(a) and str(a) != ''
        has_b = pd.notna(b) and str(b) != ''
        result.at[idx, '问题说明'] = str(event['问题类别']) + '：' + str(event['说明'])
        result.at[idx, '实测与标准'] = str(event['实测值或触发详情']) + '；条件：' + str(event['判断依据'])
        result.at[idx, '时间范围说明'] = (f'[{float(a):g}, {float(b):g})秒' if has_a and has_b else
                                           f'{float(a):g}秒附近（代表位置）' if has_a else '整份文件提示')
    for col in ['问题说明', '实测与标准', '时间范围说明']:
        if col not in result:
            result[col] = pd.Series(dtype=str)
    result = save_event_problem_report(result, out, c, spec)
    active = result[result['当前触发'] == True]
    enabled = sum(r.get('low') is not None or r.get('high') is not None for r in spec['review_rules'])
    md = ['# 数据问题总报告', '', f'检查 {len(sdf)} 份记录；当前问题事件 {len(active)} 条。CSV和本MD均按问题事件列出。',
          '通道选择采用等权指标投票：每项并列最佳各得1票，总票并列全部输出（分号分隔）。只是相对排名，不表示通过质量检查。',
          '投票项：'+json.dumps(spec['channel_selection']['metrics'], ensure_ascii=False),
          'qc_windows.csv记录每项最佳值/通道和每通道票数。best_ppg_acf及原有频率/耦合仍为最大ACF参考通道的诊断值，参考通道见acf_reference_channel。',
          '', f'普通阈值：任意规则连续触发；门槛启用={spec["review_persistence"]["enabled"]}；连续判定跨度至少 {spec["review_persistence"]["min_span_sec"]:g} 秒；已启用 {enabled} 条候选规则。',
          '步长1秒时，10秒判定跨度需要11个连续窗口；正常/无效/缺失窗口中断。达到条件后列出整段，指标允许轮换。',
          '硬件事件独立判断，不等待普通阈值的10秒门槛。'+json.dumps(spec['hardware_events'], ensure_ascii=False),
          '时间按样本行号/fs定位。秒级时间戳无法证明每个采样点完整；事件时长是按采样率估计。',
          'PPG数字边界检查不能覆盖所有模拟饱和。仅检查完全同值平线，未设置近似平线或整段自动拒收标准。',
          '未触发不等于已证实质量合格；未配置的指标范围不参与普通复核。平线、运动伪影可能符合未佩戴/运动场景。',
          '查看波形时使用同一批报告目录和原始数据目录，按session_id和start_sec选择窗口。旧人工填写保存在review_backups，本轮报告不再输出人工填写列。', '']
    md += ['## 温度传感器配置检查', '',
           '配置：'+json.dumps(spec['temperature_check'], ensure_ascii=False),
           '预期全零场景（默认14）：任意非零温度样本提示；其他已确认场景：连续0值达到配置秒数（默认2秒）提示。均为采集或硬件问题，不等待普通阈值10秒。温度异常本身不排除PPG/ACC特征。缺列、无效数值或场景未确认另行提示，不能视为温度通过。', '',
           '## 事件报告怎么读', '',
           '按复核优先级、问题类别、通道或指标、实测值或触发详情、判断依据、start_sec/end_sec和CSV起止行查看。本表仅列本轮事件，旧人工填写保存在review_backups。',
           '一行是一个问题事件或一组连续触发窗口，不要求持续满5秒。0.32～0.36秒表示约0.04秒；25Hz下对应CSV第10行（第1行为表头）。',
           '起止秒是样本序号/采样率折算的位置，不是窗口编号。CSV起止行包含首尾；整份文件提示留空；仅首次/代表位置只填起始行。窗口组范围不表示每一行都异常。',
           'review_qc_window.py需要已有5秒窗口的起点。事件0.32秒可先选start_sec=0查看[0,5)秒；不要把0.32当作滑动窗口起点。长事件可从qc_windows.csv选择多个相交窗口。',
           'qc_run_config.json是本轮完整可运行配置，包含qc、review_rules、review_persistence、hardware_events、channel_selection、temperature_check；同事可将其传给--config。qc_config_used.json和review_queue_config_used.json仍作原有追溯快照。', '']
    for _, record in sdf.iterrows():
        group = active[active.session_id == record.session_id]
        md += [f'## {record.subject_id}号 / {record.scenario_name}', '', f'文件：{record.relative_path}；问题事件 {len(group)} 条。']
        intervals = sorted((float(r.start_sec), float(r.end_sec)) for _,r in group.iterrows()
                           if pd.notna(r.start_sec) and pd.notna(r.end_sec) and r.start_sec != '' and r.end_sec != '')
        merged = []
        for a,b in intervals:
            if merged and a <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], b)
            else: merged.append([a,b])
        md.append(f'问题定位范围合并覆盖 {sum(b-a for a,b in merged):g} 秒（含窗口/代表范围，不是实际坏数据时长）。')
        if group.empty:
            md.append('本次已启用检查未触发问题；不代表所有场景标准已验证。')
        for _, r in group.iterrows():
            location = f'{r.start_sec}～{r.end_sec}秒' if r.start_sec != '' else '整份记录/位置未确定'
            md.append(f'- {r["问题类别"]}：{location}；{r["通道或指标"]}；实测：{r["实测值或触发详情"]}；依据：{r["判断依据"]}；说明：{r["说明"]}。')
        md.append('')
    (out/'qc_report.md').write_text('\n'.join(md), encoding='utf-8')
    return result


def rebuild_review_outputs(args):
    """Apply new rules to saved metrics. Refuse changed feature parameters."""
    from datetime import datetime, timezone
    import shutil
    out=Path(args.output); root=Path(args.input_dir)
    ensure_outputs_writable(out)
    used=json.loads((out/'qc_config_used.json').read_text(encoding='utf-8-sig'))
    c,spec=load_config(args.config)
    if used['qc']!=spec['qc']:
        raise ValueError('qc基础参数与原报告不同；请先普通运行V3重算特征，再生成复核清单。')
    w=pd.read_csv(out/'qc_windows.csv',low_memory=False,float_precision='round_trip',dtype={'subject_id':str,'session_id':str})
    if w.empty or w.duplicated(['session_id','start_sec','end_sec']).any():
        raise ValueError('窗口表为空或存在重复窗口')
    # Back up configuration/report/decisions before replacing any existing outputs.
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    backup=out/'review_backups'/stamp; backup.mkdir(parents=True)
    shutil.copy2(args.config,backup/'qc_thresholds_5s1s.json')
    for name in ['qc_windows.csv','manual_review_template.csv','qc_config_used.json','window_review_report.csv','scenario_review_thresholds.csv','file_review_summary.csv','review_queue_config_used.json','qc_problem_report.csv','qc_report.md','qc_run_config.json','qc_summary.csv','qc_issues.csv']:
        if (out/name).exists():
            shutil.copy2(out/name,backup/name)
    if args.derive_scenario_thresholds:
        spec=derive_scenario_rules(w,spec)
        # Validate generated rules before publishing the configuration.
        check=backup/'candidate_check.json'; check.write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding='utf-8')
        c,spec_checked=load_config(check)
        Path(args.config).write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    select_ppg_channels(w, spec)
    w.to_csv(out/'qc_windows.csv', index=False, encoding='utf-8-sig')
    used['channel_selection'] = spec['channel_selection']
    used['temperature_check'] = spec['temperature_check']
    (out/'qc_config_used.json').write_text(json.dumps(used, ensure_ascii=False, indent=2), encoding='utf-8')
    manual_path = out/'manual_review_template.csv'
    if manual_path.exists():
        manual = pd.read_csv(manual_path, keep_default_na=False, dtype={'subject_id':str, 'session_id':str})
        lookup = w.set_index(['session_id', 'start_sec', 'end_sec'])
        for idx, row in manual.iterrows():
            key = (row.session_id, float(row.start_sec), float(row.end_sec))
            if key in lookup.index:
                for col in ['best_ppg_channel', 'acf_reference_channel', 'best_ppg_vote_count']:
                    manual.at[idx, col] = lookup.at[key, col]
        manual.to_csv(manual_path, index=False, encoding='utf-8-sig')
        if not args.no_review_plots:
            write_review_pages(manual.to_dict('records'), root, out, c)
    queue=write_window_review_queue(w,root,out,c,spec)
    sdf = pd.read_csv(out/'qc_summary.csv', dtype={'subject_id':str, 'session_id':str})
    # Reinspect raw files, rather than treating stale integrity reports as current.
    current_issues = []
    for idx, record in sdf.iterrows():
        path = root/str(record.relative_path)
        try:
            raw = pd.read_csv(path)
            if set(REQUIRED).issubset(raw) and not raw.empty:
                inspect_integrity(raw[REQUIRED].apply(pd.to_numeric, errors='coerce'), record.to_dict(), c, current_issues)
            sdf.at[idx, 'temperature_event_count'] = record_temperature_issues(raw, record.to_dict(), c, spec, current_issues)
        except (OSError, ValueError, pd.errors.ParserError):
            pass  # The unified writer emits an explicit source-read failure.
    original = pd.read_csv(out/'qc_issues.csv').replace({np.nan: None}).to_dict('records')
    current_issues += [i for i in original if i['severity'] in ('PLAN', 'LABEL') or i['metric'] == 'required_columns_or_rows']
    for idx, record in sdf.iterrows():
        severities = {i['severity'] for i in current_issues if str(i.get('session_id')) == str(record.session_id)}
        sdf.at[idx, 'integrity_status'] = 'FAIL' if 'FAIL' in severities else ('WARN' if 'WARN' in severities else 'PASS')
    sdf.to_csv(out/'qc_summary.csv', index=False, encoding='utf-8-sig')
    # Update the temperature subset in the detailed issue log too; retain its other diagnostics.
    retained = [i for i in original if i['metric'] != 'temperature_sensor_config']
    refreshed = [i for i in current_issues if i['metric'] == 'temperature_sensor_config']
    pd.DataFrame(retained + refreshed, columns=ISSUE_COLUMNS).to_csv(out/'qc_issues.csv', index=False, encoding='utf-8-sig')
    # Keep excluded-window explanations in both full runs and cached report refreshes.
    for session, group in w.groupby('session_id', sort=False):
        excluded = group[~group.feature_valid.fillna(False)].sort_values('start_sec')
        if excluded.empty:
            continue
        breaks = ~np.isclose(excluded.start_sec.diff().to_numpy(), c.step_sec, atol=1e-8, rtol=0)
        for _, segment in excluded.groupby(np.cumsum(breaks)):
            add_issue(current_issues, segment.iloc[0].to_dict(), 'EXCLUDE', 'excluded_feature_windows', len(segment),
                      '窗口不包含异常格式点、异常秒或跨时间戳缺口',
                      '受采集完整性问题影响，未计算信号特征', '仅排除此段特征标定，原始记录保留供定位',
                      scope='window', start=float(segment.start_sec.min()), end=float(segment.end_sec.max()))
    write_problem_report(sdf,current_issues,queue,root,out,c,spec)
    print(f'复核清单已生成：{len(queue)}行；配置及旧结果备份：{backup}',flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir', default=str(BASE/'811佩戴检测'))
    ap.add_argument('--output', default=str(BASE/'qc_output_5s1s'))
    ap.add_argument('--config', default=str(BASE/'qc_thresholds_5s1s.json'))
    ap.add_argument('--manifest', default=str(BASE/'scenario_manifest.csv'))
    ap.add_argument('--win-sec', type=float)
    ap.add_argument('--step-sec', type=float)
    ap.add_argument('--target-duration', type=float)
    ap.add_argument('--no-review-plots', action='store_true')
    ap.add_argument('--limit', type=int, help='仅用于冒烟检查，正式分析应省略')
    ap.add_argument('--build-review-queue', action='store_true', help='复用已有窗口指标，刷新复核清单、问题CSV和MD；重新检查原始硬件事件，不重算波形特征')
    ap.add_argument('--derive-scenario-thresholds', action='store_true', help='与--build-review-queue一起使用，生成并保存各场景候选范围')
    args = ap.parse_args()
    if args.derive_scenario_thresholds and not args.build_review_queue:
        ap.error('--derive-scenario-thresholds需要--build-review-queue')
    if args.build_review_queue:
        if any(x is not None for x in [args.win_sec, args.step_sec, args.target_duration, args.limit]):
            ap.error('刷新复核清单时不能覆盖窗口/时长或使用--limit')
        rebuild_review_outputs(args)
        return
    c, spec = load_config(args.config if Path(args.config).exists() else None)
    for name in ['win_sec', 'step_sec', 'target_duration']:
        value = getattr(args, name)
        if value is not None:
            spec['qc'][name] = value
    # Revalidate overrides using the same validation path, before writing outputs.
    if any(getattr(args, name) is not None for name in ['win_sec', 'step_sec', 'target_duration']):
        temp = BASE/'.qc_cli_config_check.json'
        temp.write_text(json.dumps(spec), encoding='utf-8')
        try:
            c, spec = load_config(temp)
        finally:
            temp.unlink()
    root, out = Path(args.input_dir), Path(args.output)
    files = sorted(root.rglob('*.csv'), key=lambda p: (
        int(p.parent.name) if p.parent.name.isdigit() else 999,
        int(p.stem) if p.stem.isdigit() and 1 <= int(p.stem) <= 16 else 999, p.name))
    files = [p for p in files if not p.resolve().is_relative_to(out.resolve())]
    if args.limit is not None:
        files = files[:args.limit]
    if not files:
        raise SystemExit('没有找到CSV文件')
    manifest = {}
    # An empty --manifest= explicitly disables the mapping file; Path('') is '.'.
    if args.manifest and Path(args.manifest).is_file():
        data = pd.read_csv(args.manifest, dtype=str).fillna('')
        for _, row in data.iterrows():
            rel = row.relative_path.replace('\\', '/')
            if rel in manifest:
                raise ValueError(f'场景映射重复: {rel}')
            manifest[rel] = dict(subject_id=row.get('subject_id', ''),
                                 scenario_id=int(row.scenario_id) if row.scenario_id else None)
    out.mkdir(parents=True, exist_ok=True)
    ensure_outputs_writable(out, full=True)
    backup_review_files(out, args.config)
    summaries, windows, issues, reviews = [], [], [], []
    for i, path in enumerate(files, 1):
        summary, w, ii, rr = analyze_file(path, root, manifest, c, spec)
        summaries.append(summary); windows.append(w); issues.extend(ii); reviews.extend(rr)
        print(f'[{i}/{len(files)}] {summary["relative_path"]}: {summary["integrity_status"]}, '
              f'{summary["duration_by_samples_sec"]:.1f}s, {summary["valid_feature_windows"]}/{summary["total_windows"]} windows', flush=True)
    sdf = pd.DataFrame(summaries)
    nonempty = [w for w in windows if not w.empty]
    wdf = pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame()
    sdf.to_csv(out/'qc_summary.csv', index=False, encoding='utf-8-sig')
    wdf.to_csv(out/'qc_windows.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(issues, columns=ISSUE_COLUMNS).to_csv(out/'qc_issues.csv', index=False, encoding='utf-8-sig')
    review_path = out/'manual_review_template.csv'
    if review_path.exists():
        # Human labels survive repeat runs by stable recording + start time.
        old = pd.read_csv(review_path, dtype={'subject_id':str}).fillna('')
        labels = {(str(r.session_id), float(r.start_sec)): r for _, r in old.iterrows()}
        for r in reviews:
            prev = labels.get((r['session_id'], r['start_sec']))
            if prev is not None:
                for col in ['manual_label', 'pulse_label', 'motion_label_manual', 'coupling_label', 'scenario_confirmed', 'notes']:
                    r[col] = prev.get(col, '')
        current_files = {identity(path, root, manifest)['session_id'] for path in files}
        unmatched = old.loc[~old.session_id.astype(str).isin(current_files)]
        if not unmatched.empty:
            archive = out/'manual_review_unmatched.csv'
            if archive.exists():
                previous = pd.read_csv(archive, dtype={'subject_id':str}).fillna('')
                unmatched = pd.concat([previous, unmatched], ignore_index=True).drop_duplicates(
                    subset=['session_id', 'start_sec'], keep='last')
            unmatched.to_csv(archive, index=False, encoding='utf-8-sig')
            print(f'旧复核记录 {len(unmatched)} 行对应的源文件已不在本次输入中，已另存：{archive}', flush=True)
        current = {(r['session_id'], r['start_sec']) for r in reviews}
        reviews += [r.to_dict() for _, r in old.iterrows()
                    if str(r.session_id) in current_files
                    and (str(r.session_id), float(r.start_sec)) not in current]
    pd.DataFrame(reviews).to_csv(review_path, index=False, encoding='utf-8-sig')
    dist = distributions(wdf, out)
    (out/'qc_config_used.json').write_text(json.dumps(dict(qc=spec['qc'], review_rules=spec['review_rules'], hardware=HARDWARE,
        review_persistence=spec['review_persistence'], hardware_events=spec['hardware_events'],
        channel_selection=spec['channel_selection'], temperature_check=spec['temperature_check'],
        metadata=dict(candidate_settings=spec.get('metadata', {}), window_timing='sample_index / fs, half-open [start,end)',
                      calibration_status='No human-reviewed calibration completed; engineering defaults',
                      zero_acc_handling='ACC all-zero run >= flatline_warn_sec: dependent features unavailable, PPG retained',
                      filter_mode='V2 per-window sosfiltfilt; not certified identical to endpoint',
                      scenario_9='unconfirmed unless explicitly assigned in manifest',
                      label_source='filename/manifest; scenario execution not automatically verified')),
        ensure_ascii=False, indent=2), encoding='utf-8')
    if not args.no_review_plots:
        write_review_pages(reviews, root, out, c)
    queue = write_window_review_queue(wdf, root, out, c, spec)
    write_report(sdf, issues, dist, c, spec, out)
    write_problem_report(sdf, issues, queue, root, out, c, spec)
    print('QC finished:', out.resolve(), flush=True)


if __name__ == '__main__':
    main()
