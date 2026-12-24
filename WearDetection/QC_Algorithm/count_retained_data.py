#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统计手工筛选后保留的CSV：场景文件数、独立文件滑窗数和佩戴类别平衡。

无参数运行：通过窗口逐个添加输入文件夹，并选择输出位置。
命令行：python count_retained_data.py --input-dirs "目录A" "目录B" --output "统计结果"
报告生成后，将计入统计的CSV复制到输出目录的场景归档文件夹。
不修改或删除原始数据，不提取信号特征，也不重新执行QC。
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import shutil
import tempfile
import unicodedata
from datetime import date, datetime
from pathlib import Path

from wear_scenarios import SCENARIOS, SCENARIO_DETAILS

BASE = Path(__file__).resolve().parent
RAW_COLUMNS = {"green1", "red1", "ir1", "green2", "red2", "ir2", "accX", "accY", "accZ", "timestamp"}
WEAR_NAMES = {"wear": "佩戴", "non_wear": "未佩戴"}
MOTION_NAMES = {"static": "静止", "active": "运动"}
FILE_COLUMNS = ["输入文件夹", "相对路径", "原始文件", "场景编号", "场景名称", "场景识别依据",
                "佩戴类别", "运动状态", "采样点数", "按采样率折算时长秒", "窗口样本数", "统计状态", "说明", "归档路径"]


def normalize(text):
    """兼容全角字符、空格和常见分隔符；不依靠模糊相似度猜场景。"""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).lower())


def named_scenarios(text):
    normalized = normalize(text)
    found = {sid for sid, (name, _, _) in SCENARIOS.items() if normalize(name) in normalized}
    found.update(int(m.group(1)) for m in re.finditer(r"(?:场景|scenario)0*(1[0-6]|[1-9])(?!\d)", normalized))
    return found


def identify_scenario(path, root):
    """完整名称/显式场景编号优先；纯数字人员目录不作为场景目录。

    如“场景4/1.csv”，1可代表第1次采集，因此使用场景目录4。
    如“人员2/1.csv”，目录2是人员编号，场景来自文件名1。
    """
    file_ids = named_scenarios(path.stem)
    folder_ids = set()
    for parent in path.parents:
        folder_ids = named_scenarios(parent.name)
        if folder_ids or parent == root:
            break
    explicit = file_ids | folder_ids
    if len(explicit) > 1:
        raise ValueError(f"文件名与场景目录命名冲突，涉及场景{sorted(explicit)}")
    if explicit:
        return next(iter(explicit)), "文件名中的场景名称/编号" if file_ids else "场景文件夹名称/编号"
    stem = unicodedata.normalize("NFKC", path.stem).strip()
    if re.fullmatch(r"\d+", stem) and int(stem) in SCENARIOS:
        return int(stem), "纯数字文件名"
    raise ValueError("无法确认场景；使用1～16文件名、完整场景名或显式场景目录")


def count_samples(path):
    """流式计数，不加载整份信号。读取失败的文件不进入类别统计。"""
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            with path.open(encoding=encoding, newline="") as source:
                reader = csv.reader(source, strict=True)
                header = next(reader, [])
                header = [col.strip() for col in header]
                missing = RAW_COLUMNS - set(header)
                if missing:
                    raise ValueError("非原始信号CSV或缺少必要列：" + ", ".join(sorted(missing)))
                if len(set(header)) != len(header):
                    raise ValueError("CSV有重名表头")
                count = 0
                for row in reader:
                    if not row or (len(row) == 1 and not row[0].strip()):
                        continue  # 不把空白物理行算成采样点。
                    if len(row) != len(header):
                        raise ValueError(f"CSV第{reader.line_num}行列数与表头不一致")
                    count += 1
                if not count:
                    raise ValueError("文件没有数据行")
                return count
        except UnicodeDecodeError:
            if encoding == "gb18030":
                raise ValueError("无法按UTF-8或GB18030解码CSV") from None


def window_count(samples, window_samples, step_samples):
    # 每个文件从自身第一个样本开始滑窗；文件不足一个完整窗口时为0。
    return max(0, (samples - window_samples) // step_samples + 1)


def scan_files(roots, output, fs, window_samples, step_samples):
    records, seen, duplicates = [], set(), 0
    for root in roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() != ".csv":
                continue
            selected_path = path
            path = path.resolve()
            if path.is_relative_to(output):
                continue  # 允许输出在输入目录的独立子目录中，避免下次把报告当原始数据。
            if path in seen:
                duplicates += 1
                continue
            seen.add(path)
            record = dict.fromkeys(FILE_COLUMNS, "")
            record.update(输入文件夹=str(root), 相对路径=selected_path.relative_to(root).as_posix(), 原始文件=str(path),
                          统计状态="未计入", 采样点数=0, 按采样率折算时长秒=0, 窗口样本数=0)
            try:
                sid, origin = identify_scenario(selected_path, root)
                name, wear, motion = SCENARIOS[sid]
                record.update(场景编号=sid, 场景名称=name, 场景识别依据=origin,
                              佩戴类别=WEAR_NAMES[wear], 运动状态=MOTION_NAMES[motion])
                count = count_samples(path)
                windows = window_count(count, window_samples, step_samples)
                record.update(采样点数=count, 按采样率折算时长秒=count/fs, 窗口样本数=windows,
                              统计状态="计入", 说明="不足一个完整窗口，仅计文件数" if not windows else "按保留文件行数计算，未重新QC")
            except (OSError, ValueError, csv.Error) as exc:
                record["说明"] = str(exc)
            records.append(record)
    return records, duplicates


def totals(records):
    """场景和类别共享同一个汇总函数，避免重复统计逻辑。"""
    return {"文件数": len(records), "时长秒": sum(row["按采样率折算时长秒"] for row in records),
            "窗口样本数": sum(row["窗口样本数"] for row in records)}


def write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_reports(records, roots, output, fs, win_sec, step_sec, duplicates, source_note=None):
    included = [row for row in records if row["统计状态"] == "计入"]
    total = totals(included)
    scenarios = []
    for sid, (name, wear, motion) in SCENARIOS.items():
        scenarios.append(dict(场景编号=sid, 场景名称=name, 详细场景说明=SCENARIO_DETAILS[sid],
                              佩戴类别=WEAR_NAMES[wear], 运动状态=MOTION_NAMES[motion],
                              **totals([row for row in included if row["场景编号"] == sid])))
    classes = []
    for wear in WEAR_NAMES.values():
        group = [row for row in included if row["佩戴类别"] == wear]
        summary = dict(佩戴类别=wear, **totals(group))
        summary["文件占比"] = summary["文件数"]/total["文件数"] if total["文件数"] else 0
        summary["窗口占比"] = summary["窗口样本数"]/total["窗口样本数"] if total["窗口样本数"] else 0
        for motion in MOTION_NAMES.values():
            part = totals([row for row in group if row["运动状态"] == motion])
            summary[motion+"文件数"], summary[motion+"窗口数"] = part["文件数"], part["窗口样本数"]
        classes.append(summary)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"scenario_counts.csv", scenarios, list(scenarios[0]))
    write_csv(output/"class_balance.csv", classes, list(classes[0]))
    write_csv(output/"file_details.csv", records, FILE_COLUMNS)
    skipped = len(records)-len(included)
    # 沿用简明模板；日期、来源、总量和建议均来自本次运行，不沿用旧报告结论。
    source_note = source_note or f"共统计{len(roots)}个保留数据文件夹"
    md = ["# 保留训练数据统计", "", f"采样率 {fs:g} Hz；窗口 {win_sec:g} 秒；步长 {step_sec:g} 秒。", "",
          f"输入数据来源(截至{date.today():%Y/%m/%d}；{source_note})：", "",
          *[f"- {path.name}" for path in roots], "", "# 合格数据数量", "",
          f"1~16场景的合格数据共 {total['文件数']} 个文件、{total['时长秒']:g} 秒、{total['窗口样本数']} 个窗口。"]
    for row in classes:
        md.append(f"- {row['佩戴类别']}：{row['文件数']} 个文件（{row['文件占比']:.2%}），"
                  f"{row['窗口样本数']} 个窗口（{row['窗口占比']:.2%}）；"
                  f"静止 {row['静止窗口数']} 个窗口，运动 {row['运动窗口数']} 个窗口。")
    if skipped or duplicates:
        md += ["", f"未计入 {skipped} 个CSV（原因见file_details.csv）；重复选择同一路径跳过 {duplicates} 次。"]
    wear, non_wear = (row["窗口样本数"] for row in classes)
    if not total["窗口样本数"]:
        advice = "暂无可形成完整窗口的数据，先检查保留文件、场景命名和采集时长。"
    elif wear == non_wear:
        advice = "佩戴与未佩戴窗口数量相同；仅针对两类窗口数量，无需补充数据。"
    else:
        smaller = "未佩戴" if wear > non_wear else "佩戴"
        advice = (f"佩戴与未佩戴窗口数量有差异，{smaller}数据少 {abs(wear-non_wear)} 个窗口。"
                  f"若以两类窗口数量接近1:1为目标，优先补充{smaller}场景数据。")
    md += ["", "# 建议", "", advice, "", "## 现有1~16场景数据(根据现有数据进行补充)", "",
           "查看[scenario_counts.csv](scenario_counts.csv)；[class_balance.csv](class_balance.csv)进行对应场景数据补充。", ""]
    (output/"summary.md").write_text("\n".join(md), encoding="utf-8")
    return total


def archive_files(records, output):
    """把计入统计的原始CSV复制到场景目录；成功后才替换上次归档。

    先在输出目录内准备完整副本，复制失败时自动清理临时副本。
    重跑把上次归档改名为备份，防止新目录混入已从输入中删除的文件。
    """
    output = output.resolve()
    destination = output/"场景归档"
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise ValueError("场景归档必须是输出目录中的普通文件夹，不能是文件或符号链接")
    included = [row for row in records if row["统计状态"] == "计入"]
    roots = list(dict.fromkeys(row["输入文件夹"] for row in included))
    # 输入目录名称相同时再加入其父目录名；最终仍用序号处理所有同名冲突。
    labels = {}
    for root in roots:
        path = Path(root)
        repeated = sum(Path(other).name.casefold() == path.name.casefold() for other in roots) > 1
        labels[root] = f"{path.parent.name}__{path.name}" if repeated else path.name
    assigned, used = [], set()
    backup = None
    with tempfile.TemporaryDirectory(prefix=".scene_archive_", dir=output) as temporary:
        staging = Path(temporary).resolve()
        if staging.parent != output:
            raise ValueError("归档临时目录必须位于指定输出目录内")
        folders = {sid: f"{sid:02d}_{name}" for sid, (name, _, _) in SCENARIOS.items()}
        for folder in folders.values():
            (staging/folder).mkdir()
        for row in included:
            parts = [labels[row["输入文件夹"]], *Path(row["相对路径"]).with_suffix("").parts]
            stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", "__".join(parts)).strip(" .")[:120].rstrip(" .") or "记录"
            folder = folders[row["场景编号"]]
            name, sequence = stem+".csv", 1
            while (folder, name.casefold()) in used:
                sequence += 1
                name = f"{stem}__{sequence}.csv"
            used.add((folder, name.casefold()))
            relative = Path(folder)/name
            # 独占创建目标文件，保证不同来源的同名文件不会互相覆盖。
            with Path(row["原始文件"]).open("rb") as source, (staging/relative).open("xb") as target:
                shutil.copyfileobj(source, target)
            shutil.copystat(row["原始文件"], staging/relative)
            assigned.append((row, destination/relative))
        if destination.exists():
            backup = output/f"场景归档_备份_{datetime.now():%Y%m%d_%H%M%S_%f}"
            # 两次目录重命名都限制在本次输出目录内，不移动任何输入目录。
            if destination.resolve().parent != output or backup.resolve().parent != output:
                raise ValueError("归档或备份位置超出输出目录")
            destination.rename(backup)
        try:
            staging.rename(destination)
        except OSError:
            if backup is not None and not destination.exists():
                backup.rename(destination)
            raise
    # 安装成功后才回写路径，报告不会指向已经清理的临时文件。
    for row, target in assigned:
        row["归档路径"] = str(target)
    write_csv(output/"file_details.csv", records, FILE_COLUMNS)
    with (output/"summary.md").open("a", encoding="utf-8") as summary:
        summary.write(f"\n场景文件归档：已复制 {len(assigned)} 个原始CSV至[场景归档](场景归档/)，按1~16场景分目录，来源与去向见file_details.csv。\n")
        if backup is not None:
            summary.write(f"上次归档已保留为[{backup.name}]({backup.name}/)，本次场景目录只包含本次计入统计的文件。\n")
    return destination


def choose_folders():
    """Windows目录对话框逐次添加任意多个文件夹，取消时安全退出。"""
    import tkinter as tk
    from tkinter import filedialog, messagebox
    root = tk.Tk()
    root.withdraw()
    paths = []
    try:
        while True:
            selected = filedialog.askdirectory(parent=root, title="选择已手工筛选的可用数据文件夹")
            if not selected:
                break
            if selected not in paths:
                paths.append(selected)
            if not messagebox.askyesno("继续添加", "已选择：\n"+"\n".join(paths)+"\n\n是否再添加一个文件夹？", parent=root):
                break
        if not paths:
            return [], None
        output = filedialog.askdirectory(parent=root, title="选择统计报告保存位置（不要与输入目录相同）")
        return paths, output or None
    finally:
        root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dirs", nargs="+", help="一个或多个已筛选数据目录，递归扫描CSV")
    parser.add_argument("--output", help="输出目录；命令行默认本脚本旁retained_data_stats")
    parser.add_argument("--fs", type=float, default=25, help="所有输入文件的同步采样率，默认25Hz")
    parser.add_argument("--win-sec", type=float, default=5, help="窗口秒数，默认5")
    parser.add_argument("--step-sec", type=float, default=1, help="步长秒数，默认1")
    parser.add_argument("--source-note", help="报告来源说明，例如：共收到两份811未开AGC的佩戴检测数据集")
    args = parser.parse_args()
    if not args.input_dirs:
        args.input_dirs, selected_output = choose_folders()
        if not args.input_dirs or not selected_output:
            print("已取消，未生成报告。")
            return
        args.output = selected_output
    if not all(math.isfinite(value) and value > 0 for value in (args.fs, args.win_sec, args.step_sec)):
        parser.error("采样率、窗口和步长须为正有限数值")
    sizes = [args.fs*args.win_sec, args.fs*args.step_sec]
    if any(abs(value-round(value)) > 1e-8 or round(value) < 1 for value in sizes):
        parser.error("窗口和步长必须对应正整数个采样点")
    roots = list(dict.fromkeys(Path(path).expanduser().resolve() for path in args.input_dirs))
    if any(not path.is_dir() for path in roots):
        parser.error("输入目录不存在："+", ".join(str(path) for path in roots if not path.is_dir()))
    output = Path(args.output or BASE/"retained_data_stats").expanduser().resolve()
    if any(root.is_relative_to(output) for root in roots):
        parser.error("输出目录不能与输入目录相同或在其上级；可使用独立的统计结果子目录")
    records, duplicates = scan_files(roots, output, args.fs, round(sizes[0]), round(sizes[1]))
    total = write_reports(records, roots, output, args.fs, args.win_sec, args.step_sec, duplicates, args.source_note)
    try:
        archive = archive_files(records, output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"报告已生成，但场景归档未完成：{exc}\n请核对输出目录和文件占用情况后重跑；原始数据未修改。\n")
    print(f"统计完成：{total['文件数']} 个文件，{total['窗口样本数']} 个窗口；报告：{output}；场景归档：{archive}")


if __name__ == "__main__":
    main()
