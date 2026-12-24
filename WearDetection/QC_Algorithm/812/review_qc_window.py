#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 V3 的 qc_windows.csv 选择指定窗口复核；无参数运行打开图形界面。"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import wear_data_qc_hw_v3 as qc
import numpy as np
import pandas as pd
import matplotlib
from matplotlib.figure import Figure

BASE = Path(__file__).resolve().parent
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


def is_true(value):
    return str(value).strip().lower() == 'true'


class ReviewData:
    def __init__(self, report_dir, input_dir):
        self.report = Path(report_dir).resolve()
        self.root = Path(input_dir).resolve()
        # 使用生成报告时的配置，避免当前阈值文件后来改变造成不一致。
        spec = json.loads((self.report / 'qc_config_used.json').read_text(encoding='utf-8-sig'))
        self.config_source = 'QC运行配置'
        candidate_path = self.report / 'review_queue_config_used.json'
        if candidate_path.exists():
            candidate = json.loads(candidate_path.read_text(encoding='utf-8-sig'))
            if candidate['qc'] != spec['qc']:
                raise ValueError('复核清单的处理参数与QC结果不同，请重新生成清单。')
            spec = candidate
            self.config_source = '复核清单候选配置（review_queue_config_used.json）'
        self.config = qc.Config(**spec['qc'])
        self.spec = spec
        self.windows = pd.read_csv(self.report / 'qc_windows.csv',
                                   dtype={'session_id': str, 'relative_path': str, 'subject_id': str}, low_memory=False, float_precision='round_trip')
        required = {'session_id', 'relative_path', 'start_sec', 'end_sec'}
        if not required.issubset(self.windows.columns):
            raise ValueError('窗口表缺少字段：' + ', '.join(sorted(required - set(self.windows.columns))))
        if self.windows.empty:
            raise ValueError('窗口表为空，请先运行 V3 生成报告。')
        for key in ['session_id', 'relative_path']:
            self.windows[key] = self.windows[key].str.replace('\\', '/', regex=False)
        if self.windows.duplicated(['session_id', 'start_sec']).any():
            raise ValueError('窗口表存在重复 session_id/start_sec，无法唯一定位。')
        self.sessions = list(self.windows.session_id.drop_duplicates())
        self._cache = None

    def records(self, session):
        result = self.windows[self.windows.session_id == session.replace('\\', '/')]
        if result.empty:
            raise ValueError(f'报告中没有记录 {session}；请使用 session_id，例如 1/1.csv。')
        return result.sort_values('start_sec')

    def select(self, session, start, context=5):
        if not math.isfinite(start) or not math.isfinite(context) or start < 0 or context < 0:
            raise ValueError('起点和上下文秒数必须是有限的非负数。')
        group = self.records(session)
        match = group[np.isclose(group.start_sec.astype(float), start, atol=1e-8, rtol=0)]
        if match.empty:
            nearest = group.iloc[np.argsort(abs(group.start_sec.to_numpy(float) - start))[:3]]
            raise ValueError('报告没有此起点的窗口。附近可用起点：' + ', '.join(f'{x:g}' for x in nearest.start_sec))
        row = match.iloc[0]
        path = (self.root / row.relative_path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('报告中的原始文件路径超出了数据目录。')
        if not path.is_file():
            raise FileNotFoundError(f'找不到原始数据：{path}\n请检查数据目录；若文件已改名，请重新生成 QC 报告。')
        stat = path.stat()
        cache_key = (str(path), stat.st_mtime_ns, stat.st_size)
        if self._cache is None or self._cache[0] != cache_key:
            df = pd.read_csv(path)
            missing = set(qc.PPG + qc.ACC) - set(df.columns)
            if missing:
                raise ValueError(f'原始 CSV 缺少通道：{sorted(missing)}')
            self._cache = (cache_key, df[qc.PPG + qc.ACC].apply(pd.to_numeric, errors='coerce'))
        df = self._cache[1]
        c = self.config
        a, b = round(float(row.start_sec) * c.fs), round(float(row.end_sec) * c.fs)
        if a < 0 or b <= a or b > len(df) or b-a != round(c.win_sec*c.fs):
            raise ValueError('窗口范围与原始数据或报告配置不一致，请重新运行 QC。')
        lo, hi = max(0, a-round(context*c.fs)), min(len(df), b+round(context*c.fs))
        seg = df.iloc[a:b]
        filtered = {ch: qc.bandpass(seg[ch].to_numpy(float), c.fs, c.ppg_low, c.ppg_high) for ch in qc.PPG}
        notes = []
        if not is_true(row.get('feature_valid', False)):
            notes.append('此窗口完整性未通过：原始波形可复核，但不用于特征阈值标定。')
        if not is_true(row.get('acc_feature_valid', False)):
            notes.append('ACC 指标不可用；不得将全零曲线解释为正常静止。' + str(row.get('acc_feature_note', '')))
        # 报告未记录原始文件哈希；对可计算指标做一致性提示，不能代替完整溯源校验。
        if is_true(row.get('feature_valid', False)):
            acfs = [qc.acf_peak(filtered[ch], c.fs)[0] for ch in qc.PPG]
            finite_acfs = [x for x in acfs if np.isfinite(x)]
            checks = {f'{ch}_baseline_median_counts': float(seg[ch].median()) for ch in qc.PPG}
            checks['best_ppg_acf'] = max(finite_acfs) if finite_acfs else np.nan
            if is_true(row.get('acc_feature_valid', False)):
                ag = seg[qc.ACC].to_numpy(float) * c.acc_g_per_count
                checks['acc_sma_g'] = float(np.mean(np.sum(abs(ag-np.median(ag, axis=0)), axis=1)))
            mismatches = [key for key, value in checks.items()
                          if pd.notna(row.get(key)) and not np.isclose(float(row[key]), value, rtol=1e-6, atol=1e-8, equal_nan=True)]
            if mismatches:
                notes.append('警告：原始数据重算与报告不一致：' + ', '.join(mismatches) + '。请重新生成报告后标注。')
        text = [f'人员：{row.get("subject_id", "")}  场景：{row.get("scenario_name", "")}',
                f'投票最佳通道：{row.get("best_ppg_channel", "")}；最高票数：{row.get("best_ppg_vote_count", "未记录")}',
                f'最大ACF及原有频率/耦合指标的参考通道：{row.get("acf_reference_channel", "旧报告未记录")}',
                f'记录：{row.session_id}', f'原始文件：{path}',
                f'窗口：[{row.start_sec:g}, {row.end_sec:g}) 秒；CSV 第 {a+2}～{b+1} 行（含表头）',
                f'采样率 {c.fs:g} Hz；逐窗口带通 {c.ppg_low:g}～{c.ppg_high:g} Hz；ACC {c.acc_g_per_count:g} g/count',
                '时间按样本索引 / fs 折算；黄色区域为目标窗口。',
                f'指标读取自QC窗口表；阈值来源：{self.config_source}；候选范围尚未验证。', *notes, '', '本次报告中适用的已启用规则：']
        active = 0
        for rule in self.spec.get('review_rules', []):
            scenes = rule.get('scenarios', [])
            if scenes and row.get('scenario_id') not in scenes:
                continue
            low, high = rule.get('low'), rule.get('high')
            if low is None and high is None:
                continue
            active += 1
            value = row.get(rule['metric'], np.nan)
            status = '无法判断' if pd.isna(value) else ('超限' if (low is not None and value < low) or (high is not None and value > high) else '范围内')
            condition = rule.get('condition')
            condition_text = ''
            if condition:
                condition_value = row.get(condition['metric'], np.nan)
                condition_text = f'；条件 {condition["metric"]}>={condition["low"]:g}'
                if pd.isna(condition_value) or condition_value < condition['low']:
                    status = '不适用（条件未满足）'
            text.append(f'{rule["metric"]}: {qc.number(value)}；low={low}, high={high}{condition_text} → {status}')
        if not active:
            text.append('无。可以直接查看任意窗口，不需要先设置阈值。')
        text += ['', '窗口表的全部字段：']
        text += [f'{key} ({qc.metric_name(key)}) = {qc.number(value)}' for key, value in row.items()]
        return dict(row=row, data=df, segment=seg, filtered=filtered, a=a, b=b, lo=lo, hi=hi,
                    text='\n'.join(text), notes=notes)


def draw_figures(view, config):
    r, df, c = view['row'], view['data'], config
    title = f'{r.session_id} | {r.get("scenario_name", "")} | [{r.start_sec:g}, {r.end_sec:g}) s'
    context_t = np.arange(view['lo'], view['hi']) / c.fs
    window_t = np.arange(view['a'], view['b']) / c.fs
    figures = []
    for kind in ['raw', 'bandpass', 'acc']:
        fig = Figure(figsize=(13, 8), constrained_layout=True)
        axes = fig.subplots(3, 2 if kind != 'acc' else 1, squeeze=False)
        fig.suptitle(title + '\n' + {'raw': 'PPG 原始波形：含上下文，黄色为目标窗口',
                                    'bandpass': 'PPG 逐窗口带通：与 V3 相同，不对上下文滤波',
                                    'acc': '三轴加速度：含上下文，单位 g'}[kind], fontsize=12)
        channels = qc.ACC if kind == 'acc' else qc.PPG
        for ax, ch in zip(axes.flat, channels):
            if kind == 'bandpass':
                t, y = window_t, view['filtered'][ch]
            else:
                t = context_t
                y = df[ch].iloc[view['lo']:view['hi']].to_numpy(float)
                if kind == 'acc':
                    y = y * c.acc_g_per_count
            ax.plot(t, y, linewidth=.9, color='#2367a4')
            ax.axvspan(float(r.start_sec), float(r.end_sec), color='#ffd35b', alpha=.25)
            ax.set_title(ch, fontsize=10)
            ax.set_xlabel('从文件起点算起的时间（秒）')
            ax.set_ylabel('g' if kind == 'acc' else 'counts')
            ax.grid(alpha=.25)
            ax.ticklabel_format(axis='y', style='plain', useOffset=False)
            if not np.isfinite(y).any():
                ax.text(.5, .5, '无可绘制的有限数值', transform=ax.transAxes, ha='center')
        figures.append(fig)
    return figures


def export(view, figures, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    r = view['row']
    import re
    stem = re.sub(r'[^\w.-]+', '_', str(r.session_id)) + f'__{r.start_sec:g}-{r.end_sec:g}s'
    paths = []
    for name, fig in zip(['ppg_raw', 'ppg_bandpass', 'acc'], figures):
        path = output / f'{stem}__{name}.png'
        # 不替换 GUI 正在使用的画布。
        previous = fig.canvas
        try:
            FigureCanvasAgg(fig).print_figure(path, dpi=140)
        finally:
            fig.set_canvas(previous)
        paths.append(path)
    note = output / f'{stem}__metrics.txt'
    note.write_text(view['text'], encoding='utf-8-sig')
    return paths + [note]


def gui(args):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from tkinter.scrolledtext import ScrolledText
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    root = tk.Tk()
    root.title('V3 指定窗口波形复核（阈值标定）')
    root.geometry('1400x950')
    root.minsize(950, 650)
    top = ttk.Frame(root, padding=8)
    top.pack(fill='x')
    report = tk.StringVar(value=args.report_dir)
    source = tk.StringVar(value=args.input_dir)
    session = tk.StringVar(value=args.session or '')
    start = tk.StringVar(value=str(args.start if args.start is not None else 0))
    context = tk.StringVar(value=str(args.context))
    state = {}
    for i, (label, variable) in enumerate([('QC 输出目录', report), ('原始数据目录', source)]):
        ttk.Label(top, text=label).grid(row=i, column=0, sticky='w')
        ttk.Entry(top, textvariable=variable, width=95).grid(row=i, column=1, columnspan=5, sticky='ew')
        def browse(v=variable):
            selected = filedialog.askdirectory(parent=root, initialdir=v.get())
            if selected:
                v.set(selected)
        ttk.Button(top, text='选择目录', command=browse).grid(row=i, column=6)
    ttk.Label(top, text='记录 session_id').grid(row=2, column=0)
    sessions = ttk.Combobox(top, textvariable=session, width=35, state='readonly')
    sessions.grid(row=2, column=1)
    ttk.Label(top, text='起点 start_sec').grid(row=2, column=2)
    entry = ttk.Entry(top, textvariable=start, width=10)
    entry.grid(row=2, column=3)
    ttk.Label(top, text='前后上下文（秒）').grid(row=2, column=4)
    ttk.Entry(top, textvariable=context, width=8).grid(row=2, column=5)
    buttons = ttk.Frame(root, padding=(8, 0))
    buttons.pack(fill='x')
    status = tk.StringVar(value='选择报告目录，加载后输入窗口起点。无需先设置任何阈值。')
    ttk.Label(root, textvariable=status, wraplength=1300, padding=6).pack(fill='x')
    notebook = ttk.Notebook(root)
    notebook.pack(fill='both', expand=True)
    tabs = [ttk.Frame(notebook) for _ in range(4)]
    for tab, label in zip(tabs, ['PPG 原始（含上下文）', 'PPG 带通（目标窗口）', 'ACC（含上下文）', '指标与报告阈值']):
        notebook.add(tab, text=label)
    details = ScrolledText(tabs[3], wrap='word', font=('Microsoft YaHei', 11))
    details.pack(fill='both', expand=True)

    def show():
        try:
            if 'dataset' not in state:
                raise ValueError('请先加载报告。')
            dataset = state['dataset']
            if Path(report.get()).resolve() != dataset.report or Path(source.get()).resolve() != dataset.root:
                raise ValueError('目录已经改变，请先点击“加载报告”。')
            view = dataset.select(session.get(), float(start.get()), float(context.get()))
            figures = draw_figures(view, dataset.config)
            for tab, fig in zip(tabs[:3], figures):
                for widget in tab.winfo_children():
                    widget.destroy()
                canvas = FigureCanvasTkAgg(fig, master=tab)
                toolbar = NavigationToolbar2Tk(canvas, tab, pack_toolbar=False)
                toolbar.pack(side='bottom', fill='x')
                canvas.get_tk_widget().pack(fill='both', expand=True)
                canvas.draw()
            details.delete('1.0', 'end')
            details.insert('1.0', view['text'])
            state.update(view=view, figures=figures)
            status.set(f'{session.get()}  [{view["row"].start_sec:g}, {view["row"].end_sec:g}) 秒  ' + ' '.join(view['notes']))
        except Exception as exc:
            state.pop('view', None)
            status.set('当前选择未加载成功；旧图不代表当前选择。')
            messagebox.showerror('无法查看窗口', str(exc), parent=root)

    def load():
        try:
            dataset = ReviewData(report.get(), source.get())
            state['dataset'] = dataset
            sessions['values'] = dataset.sessions
            if session.get() not in dataset.sessions:
                session.set(dataset.sessions[0])
                start.set(f'{dataset.records(session.get()).iloc[0].start_sec:g}')
            show()
        except Exception as exc:
            state.clear()
            messagebox.showerror('无法加载报告', str(exc), parent=root)

    def change_session(event=None):
        start.set(f'{state["dataset"].records(session.get()).iloc[0].start_sec:g}')
        show()

    def move(direction):
        try:
            values = state['dataset'].records(session.get()).start_sec.to_numpy(float)
            current = float(start.get())
            candidates = values[values > current + 1e-8] if direction > 0 else values[values < current - 1e-8]
            if not len(candidates):
                status.set('已经到达该记录的第一个或最后一个窗口。')
                return
            start.set(f'{candidates[0] if direction > 0 else candidates[-1]:g}')
            show()
        except Exception as exc:
            messagebox.showerror('无法切换窗口', str(exc), parent=root)

    def save():
        if 'view' not in state:
            messagebox.showinfo('提示', '请先成功加载一个窗口。', parent=root)
            return
        directory = filedialog.askdirectory(parent=root, title='选择保存图片和指标的目录')
        if directory:
            try:
                paths = export(state['view'], state['figures'], directory)
                messagebox.showinfo('已保存', '\n'.join(str(p) for p in paths), parent=root)
            except Exception as exc:
                messagebox.showerror('保存失败', str(exc), parent=root)

    for label, command in [('加载报告', load), ('查看窗口', show), ('上一个窗口', lambda: move(-1)),
                           ('下一个窗口', lambda: move(1)), ('保存本窗口图片及指标', save)]:
        ttk.Button(buttons, text=label, command=command).pack(side='left', padx=4, pady=5)
    sessions.bind('<<ComboboxSelected>>', change_session)
    entry.bind('<Return>', lambda event: show())
    root.after(100, load)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', default=str(BASE / 'qc_report_3'))
    parser.add_argument('--input-dir', default=str(BASE / '811未开调光算法'))
    parser.add_argument('--session', help='从窗口表复制 session_id，例如 1/1.csv')
    parser.add_argument('--start', type=float, help='从窗口表复制 start_sec，例如 120')
    parser.add_argument('--context', type=float, default=5, help='原始波形前后各显示几秒，默认5秒')
    parser.add_argument('--save-dir', help='命令行导出三张图片和指标文本，不打开界面')
    args = parser.parse_args()
    if args.save_dir:
        if args.session is None or args.start is None:
            parser.error('--save-dir 需要同时指定 --session 和 --start')
        try:
            dataset = Revi
            ewData(args.report_dir, args.input_dir)
            view = dataset.select(args.session, args.start, args.context)
            for path in export(view, draw_figures(view, dataset.config), args.save_dir):
                print(path)
            for note in view['notes']:
                print(note)
        except Exception as exc:
            parser.exit(1, f'复核失败：{exc}\n')
    else:
        gui(args)


if __name__ == '__main__':
    main()

