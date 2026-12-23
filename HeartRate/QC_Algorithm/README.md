# HR_QC_Algorithm v2 — 与 HR v1.2 同源的 PPG/ACC 质量检查

> v2 保留原有 QC 标签体系和判定原则，只重做**信号处理**与**特征提取**，使窗口级特征与 `hr_algorithm_v1.2` 使用同一套定义和命名，方便人工把 QC 结果和 HR 模型逐窗口对照。


## 1. 输入目录结构

推荐结构（受试者 → 日期_场景 → 戒指/polar）：

```text
<root>/
  └── P01/
      ├── 2026-11-20_静息/
      │   ├── 戒指/心率20261120_100000.csv
      │   └── polar/二_三_2026-11-20_10-00-00.CSV[qc_report.md](qc_out_1120/qc_report.md)
      ├── 2026-11-20_站立/
      │   ├── 戒指/...
      │   └── polar/...
      └── 2026-11-20_正常走/
          ├── 戒指/...
          └── polar/...
  └── P02/    
```

也兼容：

```text
<root>/P01/2026-11-20_静息/raw/*.csv       # raw 作为 戒指 的别名
<root>/P01/2026-11-20_静息/*.csv           # 场景目录直接放 CSV/.dat/.bin（不需要“戒指”子目录）
<root>/P01/静息.csv                         # 一个受试者只有一个场景
<root>/P01/静息.csv
<root>/P01/走路.csv                         # 受试者目录下直接放多个场景 CSV
<root>/静息.csv                             # root 下直接放 CSV
```

> 扁平结构（运动数据1120 那种 `人员/静息.csv`、`人员/走路.csv`、`人员/上下摆动.csv`）也支持，脚本会把每个 CSV 当成一个场景。

### 直接拉取的 `.dat` / `.bin` 格式（无蓝牙）

支持把 USB/本地拉取的原始包直接放进目录，例如：

```text
<root>/148心率试采/
├── localfile[...]_BDED206B_9.txt.dat
├── localfile[...]_BDED206B_9.txt.bin
├── localfile[...]_EEF1206B_9.txt.dat
└── localfile[...]_EEF1206B_9.txt.bin
```

- `.dat`：文本包，每行 `packnum:...;packseq:...;seq:...;unix:...;ppg:...;x:...;y:...;z:...;`
- `.bin`：15 字节小端二进制包：`<B seq><I unix><I ppg><h x><h y><h z>`，与 `.dat` 内容一致；
- 同名 `.dat` 和 `.bin` 同时存在时只处理一份，**优先 `.dat`**，没有 `.dat` 时读取 `.bin`；
- 时间轴：首个 `unix` 秒 + 样本序号 × 10 ms（100 Hz）；
- 场景名取文件名去掉 `.txt.dat` / `.txt.bin`；
- `qc_summary.csv` 新增 `raw_format`（csv/dat/bin）和 `raw_file`（实际使用的原始文件名），方便确认实际使用的输入格式。

> 如果文件名里没有“静息/走路/站立”等活动关键词，`scene_type_cn` 仍会显示“其他”。二进制格式本身不影响脉冲检测，但活动场景需要靠命名或采集记录来对应。

### 把 `.dat` / `.bin` 转成中间 CSV

如果希望先落盘成标准 CSV、再喂给 QC：

```powershell
cd E:\PycharmProjects\ActivityHeartRate\HR_QC_Algorithm_v2
D:\anaconda3\envs\env_py311\python.exe -X utf8 convert_packed.py ^
  --root "E:\PycharmProjects\ActivityHeartRate\data\1215试采\148心率试采" ^
  --out "E:\PycharmProjects\ActivityHeartRate\data\1215试采\148心率试采_csv" ^
  --overwrite
```

输出 CSV 列：

```text
time, time_s, green, accX, accY, accZ, source_format
```

- `time`：epoch 毫秒；
- `time_s`：相对第一帧的秒数；
- `source_format`：`dat` / `bin`。

然后用 CSV 目录跑 QC：

```powershell
D:\anaconda3\envs\env_py311\python.exe -X utf8 run_qc.py ^
  --root "E:\PycharmProjects\ActivityHeartRate\data\1215试采\148心率试采_csv" ^
  --out "E:\PycharmProjects\ActivityHeartRate\data\1215试采\148心率试采_csv_QC"
```

同一条记录直接读 `.dat` 和读中间 CSV，QC 指标应完全一致；1215 试采已验证 `n_windows`、`sample_tag`、`verdict`、`qc_score` 一致。

原始戒指 CSV 至少需要这些列：

```text
time, green, accX, accY, accZ
```

Polar CSV 可选。有 Polar 时会额外计算 HR 误差、HR 可观测性、金标准覆盖率；没有 Polar 时只评估戒指自身信号质量，并在报告中标记“缺少 Polar”。

---

## 2. 安装与运行

依赖：

```text
numpy
pandas
scipy
matplotlib
openpyxl 或 xlsxwriter    # 用于 qc_summary.xlsx，没有也能输出 CSV/JSON/Markdown
```

运行：

```bash
python -X utf8 run_qc.py --config qc_config.json
```

常用参数：

```bash
# 指定数据根目录和输出目录
python -X utf8 run_qc.py --root "E:\...\sample_data" --out "E:\...\qc_out"

# 只跑某个受试者 / 某个场景
python -X utf8 run_qc.py --subject P01
python -X utf8 run_qc.py --scene 静息

# 最多跑 N 条，先快速验证
python -X utf8 run_qc.py --max-records 6

# 只出表，不画图
python -X utf8 run_qc.py --no-plots
```

默认读取脚本同目录下的 `qc_config.json`。配置文件里的相对路径以配置文件所在目录为基准。

---

## 3. 输出文件

```text
qc_out/
├── qc_report.md                 # 中文报告：顶部直接列出可用/需关注/不可用的具体记录
├── qc_summary.csv               # 每条场景记录一行（去重后的指标，含戒指/Polar 各自时长）
├── qc_subject_summary.csv       # 每个受试者一行（静息/走路/甩动汇总）
├── qc_summary.json              # 结构化结果，便于二次分析
├── qc_summary.xlsx              # Excel：records / subjects / hardware / signal
├── qc_feature_manifest.csv      # 每列特征来源：HR_v1.2_shared / QC_v2
├── qc_windows/
│   └── record_<受试者>__<场景>_windows.csv   # 8 s 窗口：HR v1.2 共享特征 + QC 专用指标
└── qc_plots/
    ├── record_<受试者>__<场景>_overview.png  # 8 面板概览（左列完整原始信号，不生成时频图）
    ├── record_<受试者>__<场景>_timestamp.png # 时间戳完整性：Δt + 累计丢失时间
    ├── dataset_summary.png                    # 数据集 4 面板汇总
    └── subject_<受试者>_summary.png           # 每个受试者的场景得分/窗口可用性
```

文件名里的 `/`、`:` 等非法字符会被替换成 `_`，因此 `P01 / 2026-11-20_静息` 会变成 `P01__2026-11-20_静息`。

### 文件时长与去重列

每张 overview 的标题和 QC 表格以**时间戳跨度（时间戳图中的时长）**为主：`ring_file_duration_s` = 时间跨度；`ring_qc_duration_s` = 裁剪后 QC 段时间跨度；`ring_actual_duration_s` = 有效采样覆盖时长（样本数 / 采样率）；`time_missing_total_s` = `ring_file_duration_s - ring_actual_duration_s`（含所有缺口）。`polar_file_duration_s` 是 Polar 文件总时长，没有 Polar 时为空/`—`。

`qc_summary.csv` 去掉了重复或派生的旧列，例如 `duration_s`、`conclusion`、`status`、`core_file_status`、`file_status`、`usable`/`usable_for_hr`、`score`、`folder`、`source_file`、`reasons`/`warnings`、`signal_notes` 等；硬件持续时间检查改用戒指原始文件时长，避免把裁剪后的 QC 段误判为文件过短。

### QC 段时长与裁剪

`ring_qc_duration_s` 和 `ring_file_duration_s` 的差值来自 `qc_config.json` 的 `trim`：

```jsonc
"trim": {
  "start_s": 60.0,   // QC 前裁掉开头 60 秒
  "end_s": 60.0      // QC 后裁掉结尾 60 秒
}
```

即按**时间戳实际时间轴**去掉开头/结尾各 1 分钟（不是按样本序号估算），不是丢包；裁剪后会重新计算窗口/特征、时间丢失指标和画图。裁剪后实际时间跨度不足 30 s 时自动不裁剪；配置设为 `0/0` 则不裁剪，两列相等。overview 和 timestamp 图都只画裁剪后的 QC 段。

### 时间戳完整性与丢数据

对 `.dat/.bin` 会检查每行样本序号 `seq`（mod 256）和 `packseq` 的跳变，对 CSV 检查相邻时间戳间隔；在 `qc_summary.csv` / 报告第 3 节输出（均针对裁剪后的 QC 段）：

- `missing_samples`：估计缺失样本数
- `time_loss_s`：估计丢失时长（秒）
- `time_loss_frac`：丢失比例
- `time_gap_count`：缺口次数
- `time_gap_max_s`：最大单次缺口（秒）

每条记录额外生成 `record_<受试者>__<场景>_timestamp.png`，样式与睡眠 QC 一致：

- 上图：原始时间戳顺序（elapsed time vs sample index，正常应近似直线）；
- 下图：相邻样本时间间隔 Δ seconds vs 本地时钟时间（log 纵轴），仅 >1 s 的间隔标红。

时间判定口径：`hardware.time_gap_threshold_s` 默认 `1.0` s，相邻样本间隔 ≤1 s 视为正常、不计入丢失；只有 >1 s 才计入 `time_loss_s` / `time_loss_frac` / `time_gap_count`，并参与硬件判定（丢失 >1% 告警、>5% 失败）。`time_short_gap_count` 单独记录 ≤1 s 的小间隔次数供参考。

## 脉冲/高频杂波检测（新增）

原始 PPG 在静息/玩手机时如果叠加脉冲、方波或高频干扰，会表现为：

- 4–10 Hz 能量相对 0.5–4 Hz 异常升高；
- 波形出现窄尖峰或阶梯状边缘；
- 正常静息波形应接近平滑脉冲，不应有密集尖峰。

v2 在每个 8 秒窗口计算：

```text
hf_noise_ratio = P(4–10 Hz) / P(0.5–4 Hz)
spike_count = 0.5 s 中值滤波残差中，幅值 > 3×脉冲 IQR 的尖峰个数
flag_impulse =
    ACC 能量 <= 60 mg 且
    (hf_noise_ratio >= 0.25 或 spike_count >= 5)
```

窗口 CSV 新增列：

```text
hf_noise_ratio
spike_count
flag_impulse
```

文件级汇总新增：

```text
hf_noise_ratio_median
hf_noise_ratio_p90
spike_count_median
impulse_frac          # 被标记窗口比例
impulse_window_count
```

判定：

- `impulse_frac >= 20%`：`sample_tag` 增加 `脉冲干扰`，`sample_weight=0.30`，结论至少“可用（需关注）”；
- `impulse_frac >= 90%`：信号判 FAIL，结论“不可用”；
- 20% 以下：不改变文件级标签，但 `qc_windows` 里对应窗口 `flag_impulse=1`，仍可人工定位“前面 OK、后面变差”的片段。

用你给的两个静息例子验证：

| 记录 | impulse_frac | 结果 |
|---|---:|---|
| XZF 2026-12-02 静息（整体 OK） | 11% | 可用，不下“脉冲干扰”文件标签 |
| LCY 2026-11-30 静息（明显尖峰） | 44% | 可用（需关注），标签“脉冲干扰” |
| WP 2026-12-09 154207（图4，偶尔干扰） | 17% | 可用，不标文件级 |
| WXM 2026-12-09 152811（图5，干扰多） | 34% | 可用（需关注），标签“脉冲干扰” |
| XZF 2026-12-07 静息（高频很强） | 100% | 不可用 |

阈值都在 `qc_config.json` 的 `window_checks` 中：

```jsonc
"hf_noise_ratio_warn": 0.25,
"impulse_motion_max_mg": 60.0,
"impulse_spike_count_warn": 5.0,
"impulse_warn_frac": 0.20,
"impulse_fail_frac": 0.90
```

## 场景类型映射（`scene_type_cn`）

v2 会先去掉场景名前面的日期，再做精确映射，因此 `qc_summary.csv` 的 `scene_type_cn` 是具体场景：

| 目录场景名 | scene_type | scene_type_cn |
|---|---|---|
| 静息 | rest | 静息 |
| 站立 | stand | 站立 |
| 玩手机 | phone | 玩手机 |
| 正常走 | walk | 正常走 |
| 快走 | fast_walk | 快走 |
| 上下楼梯 | stairs | 上下楼梯 |
| 慢跑 | jog | 慢跑 |
| 跑后恢复 | recovery | 跑后恢复 |
| 甩动 / 甩手 / 上下摆动 | shake | 甩动 |
| 无法识别 | other | 其他 |

> 如果目录/文件名只有 `心率20261209_145328` 这种时间戳，没有“静息/站立/走/跑”等活动关键词，`scene_type_cn` 只能写“其他”。脉冲检测仍会基于信号本身工作，但无法自动判断这是静息还是活动场景；建议采集时把活动写进目录名。

### 8 面板 overview 图（2 列布局）

左列是原始信号，同一时间轴，方便纵向对比偏移/噪声：

1. raw PPG 全段
2. ACC X 原始数据
3. ACC Y 原始数据
4. ACC Z 原始数据

右列是放大、滤波和金标：

5. raw PPG 放大（默认第 60 s 后取 20 s）
6. filtered PPG 放大（0.4–5 Hz + 0.55–3.5 Hz，带 HR 峰标记）
7. Polar HR 金标（没有 Polar 时显示 `no Polar file`）
8. Spectrum（raw / 0.4–5 Hz / 0.55–3.5 Hz / FFT HR）

> 左列和右列都使用按 `trim` 时间戳裁剪后的 QC 段；不裁剪时即完整原始文件。若需要看时间戳是否连续，看 `record_..._timestamp.png`（同样只展示 QC 段）。

> 所有子图标题带当前结论与 `sample_tag`（如 `[运动伪影]`、`[脉冲干扰]`）。放大窗口不取开头，避免起始瞬态影响判断；记录长度 ≥80 s 时固定从第 60 s 开始，不足 80 s 时取最后 20 s。
>
> v2 只生成 overview 概览图和数据集/受试者汇总图，不再生成 `*_spectrogram.png` 时频图；重跑时会自动清理旧版本遗留的时频图。

---

## 4. 判定体系

### 4.0 QC 区间：默认只评估中间 8 min

正式采集每个场景 10 min，训练时通常会去掉前后各 1 min，因此 QC 也默认：

```jsonc
"trim": {
  "start_s": 60.0,  // 去掉开头 60 s
  "end_s": 60.0     // 去掉结尾 60 s
}
```

- 原始 10 min → QC 中间约 8 min；
- 短记录裁剪后不足 30 s 时自动不裁剪；
- 报告里的“QC时长s”是裁剪后的实际评估时长。

### 4.1 硬件状态（hardware）

只看“设备和导出是否正常”，不因为走路信号差就判硬件坏。

| 检查项 | 说明 |
|---|---|
| 原始 CSV 可解析 | 缺列、空文件、包数太少直接失败 |
| 实测采样率 | 与标称 100 Hz 比较；偏差 >2% 关注，>10% 失败 |
| 记录时长 | <60 s 关注，<30 s 失败 |
| 丢包比例 | 由 `seq` 跳变估算；>1% 关注，>5% 失败 |
| 时间戳 | 非数值、负步进、时钟大跳变 |
| NaN | PPG/ACC 缺失比例 |
| PPG 饱和/分辨率 | 大量样本等于最大值、不同取值过少 |
| ACC 冻结 | 三轴长时间完全不变；5–30 s 关注，≥30 s 失败 |
| ACC 量程 | 按配置满量程计算峰值占比；并检测“削顶平台” |
| ACC 削顶平台 | 平台% ≥0.05% 关注，≥1% 强告警（确认量程） |
| 固件预检 | 定位超出默认导出范围的行，只作提示，不直接判失败 |

> **ACC 满量程必须按实际硬件配置**。  
> 默认 `hardware.acc_full_scale_mg = 16000`（±16 g）。  
> 如果戒指实际是 ±8 g，请改成 `8000`，否则“量程%”会偏小。  
> “平台%”不依赖满量程配置：它统计三轴中任意一轴接近本次记录峰值的样本比例，用来发现削顶。  
> 报告里的 `ACC峰值mg` 是**单轴最大绝对值**；`模长maxmg` 是三轴合成模长，可能比单轴大约 √3 倍。

### 4.2 信号质量（signal）

只看“PPG 波形是否足以做 HR 分析”，默认不把静息时 ACC 能量低算作坏窗口。

| 指标 | 通过 | 关注 | 失败 |
|---|---:|---:|---:|
| 可用窗口比例 | ≥70% | 25%–70% | <25% |
| 坏窗口比例 | ≤30% | 30%–75% | >75% |
| PPG 质量得分 | ≥55 | 30–55 | <30 |
| 峰值 SNR | ≥4 | 2–4 | <2 |
| 频谱熵 | <0.92 | ≥0.92 | — |
| AC/DC | ≥0.001 | 0.0002–0.001 | <0.0002 |
| 平坦线比例 | ≤10% | >10% | — |
| PPG-ACC 相干 | <0.80 | ≥0.80（且确实有运动） | — |
| 步态匹配窗口 | <60% | ≥60%（且确实有运动） | — |
| HR 可观测（有 Polar） | ≥50% | 10%–50% | <10% |

说明：

- `可用窗口` / `坏窗口` 按 PPG 自身判定：AC/DC 过低、平坦线、频谱过平才算坏窗口。
- 静息时 ACC 能量低是正常的，因此 `flag_acc_low` 不再直接把窗口判坏；ACC 能量改用于判断“是否真的有运动”，避免静息时 PPG-ACC 相干性虚高。
- 走路时 PPG-ACC 相干性高、步态匹配比例高，通常说明存在运动伪影；只要可用窗口和 HR 可观测性仍然高，结论仍是“可用（需关注）”，不会直接判不可用。
- **甩动场景**只用于检查 ACC 量程。甩动段 PPG 本身不适合做 HR，因此甩动信号差只会标记“可用（需关注）/确认量程”，不会把整个戒指判成不可用。

### 4.3 综合结论

| 结论 | 含义 | 建议 |
|---|---|---|
| 可用 | 硬件通过、信号通过 | 可直接使用 |
| 可用（需关注） | 硬件或信号有告警，但未失败 | 可用；建议复测/关注告警项 |
| 不可用（硬件） | 时长、采样率、丢包、时间戳、NaN、冻结等硬件问题 | 更换戒指或检查硬件后补采 |
| 不可用（信号） | 静息/走路 PPG 可用窗口太少、SNR 太低、频谱过平 | 检查佩戴松紧/防滑后复测；仍差则换戒指补采 |

每条记录还会输出 `training_use`：

| training_use | 含义 |
|---|---|
| 可直接用于训练 | 通过，质量稳定 |
| 可用于训练（困难/需关注样本，建议降权） | 运动伪影/HR 可观测性偏低/低幅等，但不属于坏数据；训练时建议降权或作为困难样本 |
| 不建议用于训练（需补采/换戒指） | 硬件失败或信号严重不足 |

同时输出 `sample_tag` 和 `sample_weight`：

| sample_tag | 含义 | sample_weight |
|---|---|---:|
| 优质 | 无明显问题 | 1.00 |
| 运动伪影 | PPG-ACC 相干高/步态污染 | 0.75 |
| 低幅 | AC/DC 偏低或 PPG 质量偏低 | 0.65 |
| 运动伪影+HR弱可观测 | 运动伪影 + HR 可观测性低 | 0.55 |
| 脉冲干扰 | 静息段存在脉冲/高频加性杂波（窗口比例 ≥20%） | 0.30 |
| 不可用 | 硬件/信号严重不足 | 0.00 |

受试者级汇总优先看**静息 + 全部活动场景**：

- 静息/活动任一不可用 → `不可用 / 需补采`
- 只有甩动不可用 → `可用（ACC 异常）`，确认量程或减幅复测
- 静息/活动有告警 → `可用（需关注）`
- 全部通过 → `可用`

---

## 5. 配置说明

`qc_config.json` 支持 `//` 行内注释，主要字段如下：

```jsonc
{
  "paths": {
    "input_root": "...",
    "report_output_dir": "..."
  },
  "input": {
    "raw_subdir": "戒指",
    "polar_subdir": "polar",
    "sample_rate_hz": 100.0,
    "packet_rows": 10,
    "write_preprocessed_data": false
  },
  "windows": {
    "window_sec": 5.0,
    "step_sec": 1.0
  },
  "trim": {
    "start_s": 60.0,
    "end_s": 60.0
  },
  "hardware": {
    "acc_full_scale_mg": 16000.0,
    "min_duration_s": 60.0,
    "min_duration_fail_s": 30.0,
    "max_packet_loss_frac": 0.01,
    "max_saturation_frac": 0.01,
    "freeze_fail_s": 30.0
  },
  "signal": {
    "usable_pass_frac": 0.70,
    "usable_fail_frac": 0.25,
    "bad_window_pass_frac": 0.30,
    "bad_window_fail_frac": 0.75,
    "ppg_score_pass": 55.0,
    "ppg_score_fail": 30.0,
    "snr_pass": 4.0,
    "snr_fail": 2.0,
    "entropy_warn": 0.92,
    "acdc_warn": 0.0010,
    "hr_observable_pass_frac": 0.50,
    "hr_observable_fail_frac": 0.10
  }
}
```

阈值是筛查阈值，不是算法精度指标。换硬件、换佩戴方式、换人群后建议重新校准。

---

## 6. 示例

仓库自带 `sample_data`：

```text
sample_data/
  P01/
    慢走/          戒指 + polar
    玩手机/        戒指 + polar
    站立不动/      戒指 + polar
    静息/          只有戒指（用于测试缺少 Polar 分支）
  P02/
    慢走/          戒指 + polar
    静息/          只有戒指
```

运行：

```bash
python -X utf8 run_qc.py --config qc_config.json
```

也可以直接跑扁平结构：

```bash
python -X utf8 run_qc.py ^
  --root "E:\PycharmProjects\ActivityHeartRate\data\148正式采集数据" ^
  --out "E:\PycharmProjects\ActivityHeartRate\HR_QC_Algorithm_v2\qc_out"
```

---

## 7. 和旧 QC 的关系

- v2 的 `qc_features_v2.py` 直接来自 `hr_algorithm_v1.2/hr_common/features_v12.py`，共享 32 个特征的信号处理和命名。
- v2 把窗口从 5 秒改为 8 秒，并把 PPG 滤波改为 v1.2 的双频带；QC 判定标签和权重规则保持不变。
- `qc_core.py` 复用旧 `QC_Algorithm/hr_data_qc.py` 的底层能力：时间戳归一化、`load_raw`、`load_polar`、`window_metrics`、`check_record`、8 面板绘图。
- 新入口 `run_qc.py` 负责：
  - 多受试者/多场景目录发现；
  - `戒指` + 可选 `polar` 配对；
  - 独立的 `hardware_status` 和 `signal_status`；
  - 按受试者/场景汇总；
  - Markdown/CSV/JSON/XLSX 和多图表输出。
- 新脚本关闭了 `write_preprocessed_data`，避免不同受试者同名 CSV 在 `preprocess_data/raw` 下冲突。

---

## 8. 常见问题

**Q：没有 Polar 会不会判不可用？**  
A：不会。缺少 Polar 只标记“缺少 Polar 金标”，HR 误差/HR 可观测性/覆盖率相关字段留空，戒指数据仍按自身信号质量正常评估。

**Q：走路全是“可用（需关注）”正常吗？**  
A：正常。走路存在步态/运动伪影，PPG-ACC 相干性通常会偏高。只要可用窗口和 HR 可观测性高，就说明戒指数据可用；算法训练时需要抗运动处理。

**Q：ACC 量程到底是多少？**  
A：看硬件规格。默认按 ±16 g 配置；如果确认是 ±8 g，把 `hardware.acc_full_scale_mg` 改成 `8000`。甩动段出现平台/削顶时，报告会提示“确认 ACC 量程”。

**Q：为什么静息的旧 QC 可用窗口是 0%，新 QC 是 90%+？**  
A：旧 QC 把“ACC 能量过低”算作不可用，但静息时 ACC 本来就接近 0。新 QC 的 PPG 可用窗口只看 PPG 自身（AC/DC、平坦线、频谱熵），ACC 能量只用于判断运动强度。

**Q：文件夹里只有姓名+MAC，没有戒指圈号怎么办？**  
A：先按 MAC 出结论，再让试采人员把 MAC 映射到 7/8/9/10/12 圈号；QC 本身不依赖圈号。
