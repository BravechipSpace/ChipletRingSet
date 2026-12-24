睡眠戒指数据 QC 工具使用说明
============================

一、文件说明
------------
请将以下三个文件放在同一个文件夹中：
  1. sleep_data_qc.py   QC 分析主程序
  2. qc_config.json     输入路径、CSV 格式和 QC 参数
  3. README.txt         本使用说明

程序使用 JSON 配置，不需要安装 PyYAML。配置文件中的 // 中文注释由程序读取时自动剥离，修改参数时请保留双引号、逗号和大括号等 JSON 结构。

二、运行环境和依赖
------------------
建议使用 64 位 Python 3.10 或 3.11。脚本依赖以下第三方库：
  - NumPy：数组计算
  - SciPy：滤波、峰值检测和信号统计
  - Matplotlib：生成整夜信号/时间戳/波形图像（未安装时自动跳过图像，只生成 txt）

argparse、csv、json、math、sys、time、datetime、pathlib 等其余模块均为 Python 标准库，不需要单独安装。

在 Windows 命令提示符或 PowerShell 中，先切换到项目目录，再安装依赖：

  python -m pip install numpy scipy matplotlib

如果使用 Anaconda 环境，请先激活运行 QC 的同一个环境，再执行 pip 安装。例如：

  conda activate env_py311
  python -m pip install numpy scipy matplotlib

安装完成后可查看版本：

  python --version
  python -m pip show numpy scipy matplotlib

请确保安装依赖和运行脚本使用的是同一个 Python 环境。若电脑不能联网，可让管理员准备与 Python 版本匹配的 NumPy、SciPy 安装包后离线安装。

三、运行方法
------------
方法 A：脚本和 qc_config.json 位于同一文件夹时，直接运行：

  python sleep_data_qc.py

方法 B：明确指定配置文件的绝对路径：

  python sleep_data_qc.py --config "E:\PycharmProjects\SleepStage\QC\qc_config.json"

如果配置文件不在示例路径，请将命令中的路径替换为实际 qc_config.json 的绝对路径。

四、运行前必须检查的配置
------------------------
用文本编辑器打开 qc_config.json。优先检查以下字段：

1. paths.input_root
   输入数据根目录，必须填写绝对路径（该目录下可包含多组受试者数据）。

2. paths.report_output_dir
   QC 报告保存目录，必须填写绝对路径。目录不存在时程序会自动创建。

3. input.file_pattern
   要处理的 CSV 文件名匹配规则。默认是 010203040506_*.csv；如果同事的数据文件名前缀不同，需要修改此项。

4. input.timestamp_column 和 input.timestamp_unit
   分别是时间戳列名和时间戳单位。根据CSV里的时间戳列名修改，这里为 time，单位为 unix_milliseconds（默认到毫秒，不用改）。

5. input.sample_rate_hz
   设备采样率，默认 25 Hz。应根据实际设备数据填写。

6. input.acc_columns 和 input.ppg_channels
   三轴 ACC 列名及 PPG 所有通道列名必须与 CSV 表头完全一致。默认 ACC 为 accX、accY、accZ；PPG 为 greenData、redData、irData。列名大小写也必须一致。

7. input.column_aliases
   不同导出工具的表头可能不同，这里配置标准名到别名的映射；程序优先使用标准名，找不到时再按别名查找。例如：
   beijing_time -> time、gre_data -> greenData、red_data -> redData、ir_data -> irData、acc_x -> accX。
   同一被试目录下所有匹配 file_pattern 的 CSV 会自动按文件顺序拼接；单个文件失败不会中断整组，最终报错会列出失败文件及原因。

五、输入数据目录结构
--------------------
input.subject_folders 支持两种扫描方式：

- recursive（默认，推荐）：递归遍历 input_root 下所有层级，凡“直接包含匹配 file_pattern 的 CSV”的文件夹都作为一个独立数据组；不含匹配 CSV 的目录（例如 PSG 目录）自动跳过。报告组名为相对 input_root 的路径，例如 `01_汪前想/晚睡/1A1F_右_FileList`。
- immediate_subfolders：只扫描 input_root 下的一级子目录（兼容旧行为）。

例如目录：

  睡眠数据-委外/
    01_汪前想/
      午睡/
        2820_左_FileList/
          010203040506_*.csv
      晚睡/
        1A1F_右_FileList/
          010203040506_*.csv
    02_邢文芹/
      晚睡/
        969F_右_FileList/
          010203040506_*.csv

recursive 会找到 `01_汪前想/午睡/2820_左_FileList`、`01_汪前想/晚睡/1A1F_右_FileList`、`02_邢文芹/晚睡/969F_右_FileList` 等所有含匹配 CSV 的目录；同一目录里的多个 CSV 仍按文件名顺序自动拼接。

每个 CSV 至少需要包含配置中指定的时间戳列。ACC 和 PPG 列应按配置提供；缺少的信号列会影响相应指标或完整性判断。

六、其他 QC 参数
----------------
qc_config.json 中 acc、ppg、windows 和 data_integrity 区域还包含滤波频段、滑动窗口、阈值、评分权重及完整性判断参数。每个参数后均有中文 // 注释。

一般使用时只需先核对第四节列出的路径、文件名、时间戳、采样率和列名。其余阈值会直接影响 QC 判定与综合评分；如需调整，请记录变更内容，并确保比较不同批次结果时使用相同参数。

本次增强的五项指标：

1. 数据完整性新增“每秒采样点数”块
   - 输出精确标称秒、容差内秒、非标称秒、点数分布、估计缺失点数/包数和时间戳分辨率。
   - “有效采样率”行同时给出采样完整度和 NaN 异常秒，避免把“丢失率 0.00%”误解为没有丢点。
   - 相关配置：per_second_count_tolerance_fraction、non_nominal_seconds_warning_pct、enforce_non_nominal_seconds、minimum_completeness_pct。

2. 基线漂移区分“渐变型”和“阶跃型”
   - 报告同时给出“基线漂移”和“直流阶跃”；只有持续性的电平改变才计为阶跃，短暂运动不计。
   - 相关配置：step_min_pct、step_window_sec、step_excellent_below_pct、step_normal_below_pct、step_attention_below_pct。

3. DC-SNR 使用固定物理噪声带
   - 默认固定为 6–10Hz，25Hz 和 50Hz 固件的数据可直接比较；报告会在 DC-SNR 后标注实际频带。
   - 相关配置：noise_band_low_hz、noise_band_high_hz、nyquist_fraction_limit。

4. 时间戳清洗与每组时长
   - 先按 `session_gap_hours` 把时间戳分成若干时间簇，只保留行数最多的主记录；夜间记录中夹带的少量孤立片段会被排除。
   - 再以中位时间为基准，默认保留 ±36 小时内的行；1970/2106 等异常时间戳会被排除并在报告中列出，避免按异常跨度分配超大数组。
   - 报告新增“时间范围 / 总时长 / 有数据时长 / 文件数 / 时间簇 / 异常时间戳”字段。
   - 相关配置：session_gap_hours、timestamp_valid_window_hours、max_analysis_span_hours、timestamp_outlier_warning_pct、timestamp_outlier_reject_pct。

5. IBI 极性自动选择
   - 旧版用 `skew < 0` 翻转 PPG 信号，波形/通道变化时可能翻反，导致 IBI 异常虚高（实测同一段数据可从 38% 降到 1.9%）。
   - 新版同时尝试正/反极性，按有效 IBI 比例和 IBI 变异系数选峰；相关配置：polarity_selection。

注意：input.sample_rate_hz 必须与当批数据一致（25Hz 固件填 25，50Hz 固件填 50）。填错会导致完整度、每秒点数和非标称秒统计全部失真。

七、报告和运行过程
------------------
每次运行会在 report_output_dir 下创建一个报告文件夹：

  report_output_dir/
    睡眠数据QC报告_年月日时分/
      睡眠数据QC报告_年月日时分.txt
      <组名>_signals.png
      <组名>_sample_rate.png
      <组名>_timestamps.png
      <组名>_ppg_zoom.png
      图像说明.txt

报告顶部汇总表：
- 【各组概览】表包含：组名、时间、时长、完整度、最佳通道、green分数、说明、PSG、PSG开始、PSG结束、PSG时长、PSG帧数。
- PSG 自动从 `<session>/PSG/` 下查找 `睡眠分期.txt`，取首帧开始到尾帧结束；没有 PSG 时 PSG 列写“无”，其余 PSG 列写“-”。

图像说明：
- <组名>_signals.png：3 个 PPG 原始波形（green/red/ir 分开展示，未归一化、未加粗）+ ACC 合加速度，共 4 个子图；右侧附各通道指标摘要。
- <组名>_sample_rate.png：ACC 与 PPG 的每秒有效样本数，横轴时间，红色 expected 与橙色 actual 采样率线。
- <组名>_timestamps.png：上图为原始时间戳顺序（正常应近似一条直线）；下图为相邻唯一秒的 Δ seconds（1/2/3s...，>5s 缺口红点）。
- <组名>_ppg_zoom.png：最佳 PPG 通道在 20%/50%/80% 处的 5 分钟趋势和 30 秒原始/0.5–4Hz 波形抽查。
- 图像可通过 qc_config.json 的 report.generate_plots / plot_max_points / plot_dpi / plot_formats 调整；关闭后只生成 txt。

指标口径：
- 30s 窗、5s 步：检测率、PPI、运动伪影、动态活动；报告显示这些窗口统计的均值/比例。
- 整段信号：IBI 异常、DC-SNR、尖峰率、ACC 冻结/平线。
- 1s 桶：总体完整度、每秒采样点数、非标称秒。

程序启动后会先创建报告文件夹，并在 txt 顶部显示开始时间、数据组数量和全局汇总占位字段。每处理完一个数据组，结果和该组耗时会立即追加到报告并刷新；所有数据组完成后，程序会将可用/不可用数据名单、各自数量、总耗时和结束时间回填到报告顶部。

控制台会显示每组开始/完成状态及该组耗时，全部处理结束后显示总耗时、报告文件夹和 txt 路径。运行期间可打开报告或图像查看已经完成的数据组。

八、常见问题
------------
1. 提示找不到输入根目录：检查 paths.input_root 是否写成存在的绝对路径。
2. 提示没有匹配的 CSV 文件：检查 input.file_pattern；如果数据在多层子目录下，把 input.subject_folders 设为 recursive（默认已设置）。
3. 提示缺少时间列：检查 input.timestamp_column 或 input.column_aliases 是否覆盖了实际表头（例如 beijing_time）。
4. 提示找不到 numpy 或 scipy：激活运行脚本的 Python 环境，再执行 python -m pip install numpy scipy。
5. 中文乱码：检查 input.encoding；报告编码默认 utf-8-sig，可用常见文本编辑器打开。
6. 配置解析错误：检查引号、逗号和括号是否完整。行尾 // 注释可以保留，但不要把注释写进字符串值中。
7. MemoryError（如 Unable to allocate 32.0 GiB）：通常是时间戳混入 1970/2106 等异常值导致跨度极大。本版会按 timestamp_valid_window_hours 自动排除异常行；若仍出现，检查原始 time 列，并确认 max_analysis_span_hours 没有被设得过大。
8. IBI 异常率特别高（如 30–40%）：多数是 PPG 极性翻转错误。本版会同时尝试正/反极性，按 IBI 规整度自动选峰（polarity_selection=true）；若仍高，检查该通道质量或改用最佳通道。
9. 时间范围横跨 20 小时、完整度很低：目录里可能夹带少量孤立时间戳。本版按 session_gap_hours 保留行数最多的主记录，并报告“时间簇”和已排除行数；如需分析多个独立时段，请拆分目录或调整 session_gap_hours。
10. 处理失败 OSError: [Errno 22] Invalid argument：常见于异常时间戳（如 1970-01-01 00:00 本地时间，在 Windows 下是负 Unix 时间）转 datetime 时失败。本版已对时间格式化做保护，异常范围会显示为“异常时间戳(...)”；若仍出现，请检查原始 time 列。

如需协助排查，请一并提供报错全文、qc_config.json（注意移除不应共享的路径信息）及对应 CSV 表头。
