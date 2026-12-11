# 勇芯智能戒指多模态健康数据集（ChipletRingSet）

> 版本：`v1.1.0-draft` · 更新：2026-12-10
>
> 数据许可：CC BY 4.0（建议） · 代码许可：MIT（建议）
>
> 说明：本仓库按“一个算法一个文件夹”组织，每个算法包含独立的 `README.md`、`data/` 和 `QC_Algorithm/` 目录。当前包含睡眠、心率、血氧、佩戴检测、计步、温度 6 类数据；静息心率与运动心率合并为“心率”。

---

## 1. 数据集简介

ChipletRingSet 是面向智能戒指算法研发的多模态健康数据集。数据由勇芯智能戒指采集，参考设备包括 Polar 心率带、Masimo 血氧仪、PSG 多导睡眠监测、iButton 温度记录仪等，或使用人工标注（具体以各算法说明为准）。

数据集保留戒指原始 PPG/ACC/温度、参考设备数据、场景日志和质量控制结论，适用于心率估计、血氧校准、睡眠分期、佩戴检测、计步和皮温趋势分析等任务。

---

## 2. 算法与数据概览

| 算法/数据 | 用途 | 主要信号 | 参考标准 | 典型场景 | 说明 |
|---|---|---|---|---|---|
| [睡眠](Sleep/README.md) | 睡眠分期、入睡/出睡检测、假睡眠抑制 | PPG、ACC、温度 | PSG 标签 | 夜间睡眠、玩手机、摘戒指、午睡 | 双戒指（左+右） |
| [心率](HeartRate/README.md) | 静息/运动 HR、HRV、运动伪影抑制 | PPG、ACC | Polar 心率带 | 静坐、站立、平躺、走路、跑步、睡眠 | 静息与运动合并 |
| [计步](Steps/README.md) | 步数、误计步评估 | ACC | Yamax SW200 Digi-walker | 走路、上下楼梯、办公打字、吃饭 | 4 个核心场景 |
| [温度](Temperature/README.md) | 皮温趋势、冷热响应、睡眠温度 | 温度、PPG、ACC | iButton DS1922L | 静坐、运动、冷热、整晚睡眠 | 指端皮温，不是核心体温 |
| [血氧](Spo2/README.md) | SpO₂ 校准与验证 | PPG | Masimo | 静坐、站立、低氧、常氧 | 低氧为小样本 |
| [佩戴检测](WearDetection/README.md) | 佩戴/非佩戴分类、睡眠误判抑制 | PPG、ACC、温度 | 场景标签 + 时间日志 | 静止/走路/运动×松紧度、未佩戴、遮挡、冷热/光、全天佩戴 | 16 个场景 |

### 数据规模

| 数据 | 方案设计规模 |
|---|---|
| 睡眠 | 10 人 × 4 场景 × 2 手指 |
| 心率 | 10 人 × 8 场景 |
| 计步 | 10 人 × 4 场景 |
| 温度 | 10 人 × 4 场景 |
| 血氧 | 10 人（低氧 3 人 × 3 次） |
| 佩戴检测 | 10 人 × 16 场景 |

> 上表为采集方案与规模，不等同于最终开源数据量。正式发布时以各 `data/` 目录和数据索引为准。

---

## 3. 目录结构

```text
ChipletRingSet/
├── README.md                  # 本文件：总览
├── Sleep/
│   ├── README.md              # 睡眠采集说明
│   ├── data/                  # 睡眠数据
│   └── QC_Algorithm/          # 睡眠质控脚本与报告
├── HeartRate/
│   ├── README.md              # 心率采集说明
│   ├── data/
│   └── QC_Algorithm/
├── Steps/
│   ├── README.md              # 计步采集说明
│   ├── data/
│   └── QC_Algorithm/
├── Temperature/
│   ├── README.md              # 温度采集说明
│   ├── data/
│   └── QC_Algorithm/
├── Spo2/
│   ├── README.md              # 血氧采集说明
│   ├── data/
│   └── QC_Algorithm/
└── WearDetection/
    ├── README.md              # 佩戴检测采集说明
    ├── data/
    └── QC_Algorithm/
```

每个 `data/` 目录建议按 `sub-XXX/ses-XXX/` 组织；具体文件命名见各算法说明。

### 3.1 QC_Algorithm 目录约定

每个算法目录下均包含 `QC_Algorithm/`，用于该模态的数据质量检查和可用性判定。建议结构：

| 文件/目录 | 作用 |
|---|---|
| `README.md` | 该模态 QC 说明、运行方法、阈值和输出字段 |
| `run_qc.py` | QC 入口脚本 |
| `qc_config.json` | 采样率、窗口、阈值、参考设备等配置 |


使用建议：

- 训练/评测前先运行对应算法的 `QC_Algorithm`，按 `qc_status` 过滤或降权。
- 阈值放在 `qc_config.json`，不要硬编码；数据/固件更新后重新运行。
- QC 报告与数据版本一起归档，保留运行日期、代码版本和配置。

---

## 4. 通用采集规范

- **环境**：室温 22~25°C，安静、无强电磁干扰、无阳光直射；睡眠场景记录室温、寝具和光照。
- **受试者准备**：采集前 2 小时避免剧烈运动、咖啡因、酒精和吸烟；排空膀胱；静息场景前安静休息 5 分钟。
- **佩戴**：戒指默认佩戴在非优势手食指（睡眠场景双手各戴一枚），松紧以舒适、不滑动、不勒手为准；血氧场景建议偏紧。
- **时间同步**：所有设备与同一台手机/工作站进行 NTP 或手动校准；场景开始、结束和关键事件（入睡、醒来、起夜、摘戴、运动起止）记录精确到秒。
- **设备记录**：每条记录保存戒指型号、固件/硬件版本、App 版本、戒指尺寸、佩戴位置和松紧度。
- **去标识化**：发布前删除姓名、手机号、身份证号、住址、MAC、SN、Oura Token、账号 ID 和精确地理位置；日期可按受试者偏移。

---

## 5. 数据格式约定

| 文件 | 内容 | 主要字段 |
|---|---|---|
| `ring.csv` | 戒指原始 PPG/ACC/温度 | `seq, number, time, greenData, redData, irData, accX, accY, accZ, temperature` |
| `polar.csv` | Polar 心率 | `time, hr_bpm, rr_ms` |
| `reference_spo2.csv` | Masimo 参考血氧 | `timestamp, spo2_pct, pulse_rate_bpm, perfusion_index` |
| `psg_stages.csv` | PSG 睡眠分期 | `epoch_start, epoch_end, stage` |
| `reference_temp.csv` | iButton | `timestamp, temp_c` |
| `steps.csv` | 计步结果 | `scenario, start_steps, end_steps, steps_delta, actual_steps, timestamp` |
| `wear.csv` | 佩戴标签 | `timestamp, wear_state, confidence` |
| `session.json` | 会话元数据 | `subject_id, device_id, firmware, position, fit, scenario, operator` |

> 字段名和单位以各算法 `README.md` 为准；`ring.csv` 中 `time` 的单位（ms/采样计数）、`greenData/redData/irData` 的 ADC 量纲、ACC 单位和量程需在数据字典中明确。

---

## 6. 使用建议

- 按 **受试者** 划分训练/验证/测试集，避免同一受试者跨集合泄漏。
- 睡眠按“受试者 + 夜晚”划分；同一夜晚的左右手数据放在同一集合。
- 心率/血氧/佩戴检测/计步按“受试者 + 场景”划分，报告分场景指标。
- 训练/评测前先运行对应算法的 `QC_Algorithm`，按 `qc_status` 过滤或降权。
- 对质控标记为“需关注”的样本降权或单独报告；“不可用”样本不建议用于训练。

---

## 7. 伦理、许可与引用

- **伦理**：本研究经【待填写：机构名称】伦理委员会审批（批件号：【待填写】），受试者签署知情同意书。
- **许可**：数据建议 CC BY 4.0，代码建议 MIT；第三方设备（Polar、Oura、Masimo 等）数据再分发前需确认许可。
- **医学声明**：仅供研究与教学，不用于临床诊断。
- **引用**：

```bibtex
@dataset{chipletringset_2026,
  title     = {ChipletRingSet: A Multi-modal Health Dataset for Smart Rings},
  author    = {{Yongxin Team}},
  year      = {2026},
  version   = {1.1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.XXXXXXX}
}
```

---

## 8. 算法文档索引

| 文档 | 内容 |
|---|---|
| [睡眠](Sleep/README.md) | 4 场景、双戒指、PSG/睡眠日志、数据格式 |
| [心率](HeartRate/README.md) | 静息+运动 8 场景、Polar 金标、数据格式 |
| [计步](Steps/README.md) | 走路、上下楼梯、办公打字、吃饭 |
| [温度](Temperature/README.md) | 室内/室外/运动、冷热、睡眠、iButton |
| [血氧](Spo2/README.md) | 静坐/站立/低氧/睡眠/进食、参考设备现状 |
| [佩戴检测](WearDetection/README.md) | 16 场景、松紧度、未佩戴、冷热/光、全天佩戴 |

---

> 本文档为中文草案。各算法说明中的“待确认/待补充”内容需在正式开源前补齐。
