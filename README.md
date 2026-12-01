# 沪深300状态感知多因子增强策略

本仓库保存基本面量化投资分析课程小组项目的代码交付材料。项目基于沪深300历史成分股，使用五因子构建选股策略，并通过回测与对照实验检验策略表现。冻结主策略采用 IC 加权与过热过滤，不启用择时和缓冲区；由于缺少可靠的历史行业数据，因子仅进行市值中性化。

## 1. 代码包下载与还原

最终提交的冻结代码以分卷保存在 [deliveries/20261122](deliveries/20261122/)；归档交付对应提交 `f9dfb7f617e85f7fa38ec8572d34888fcf4c474c`。请将以下文件全部下载到同一文件夹：

- `hs300_package.zip.part001` 至 `hs300_package.zip.part004`；
- `分卷校验清单.json`；
- `还原代码包.py`。

在该文件夹打开 Windows PowerShell，使用 Python 3.12 运行：

```powershell
py -3.12 还原代码包.py
```

脚本校验分卷并生成 `还原后的沪深300代码.zip`。解压后进入代码根目录，进一步说明见包内 `README.md` 和 [代码修改与入库说明](deliveries/20261122/代码修改与入库说明_20261122.md)。

## 2. 数据和信号

完整数据 `integrated_team_20261117_v2` 不包含在仓库中，由小组通过微信压缩包单独提供；解压时请保留全部子目录。本项目的回测使用 `review_only/D_tradable_booleans_assumptions.parquet` 交易状态假设表，相关假设见课程报告。

复现样本外主策略还需小组另行提供 `signals_oos` 文件夹，并在样本外配置副本中指定其实际路径。全区间 `signals` 和另行提供的 `参数演示.py` 供参数演示使用；演示工具不属于原冻结归档，演示结果不替代报告正式结果。

## 3. 运行环境与安装

以下示例适用于 Windows PowerShell。已核对的运行环境为 Python 3.12；在解压后的代码根目录创建虚拟环境并安装依赖：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
```

主要依赖包括 NumPy、pandas、PyArrow、PyYAML 和 matplotlib；具体版本及测试依赖请查看代码包内的 requirements 文件。所列文件不是包含全部传递依赖的完整环境锁文件。

## 4. 运行冻结主策略（样本内）

在代码根目录执行以下命令，把数据目录替换为自己的实际路径，并使用一个新结果目录：

```powershell
.\.venv\Scripts\python.exe scripts/run_with_v2.py --data-dir "D:\数据\integrated_team_20261117_v2" --summary-dir "results\我的样本内复现"
```

运行完成后，结果目录中的 `summary.csv` 和 `runs/V7_main_frozen/metrics.json`、`nav.csv`、`trades.csv` 等文件可用于检查结果。本机已完成的一次样本内复现显示累计收益约 134.58%、年化收益约 16.08%；指标应在相同数据、信号和配置下核对。

## 5. 样本外与测试

样本外主策略使用 `configs/main_oos.yaml` 与 `configs/oos/OOS_1_main.yaml`。请复制主配置后，将副本中的 `data_dir` 与 `strategy.signals_dir` 分别指向单独提供的 v2 数据和 `signals_oos` 文件夹，再在代码根目录运行：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m src.app.run_batch --base configs/main_oos-local.yaml --ablation-dir configs/oos --only OOS_1_main --summary-dir "results\我的样本外复现"
```

上述 `main_oos-local.yaml` 是自行创建并配置好路径的副本。自动化测试可在代码根目录运行：

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests tests_c
```

本项目为课程研究；具体实验口径、数据假设与结果解释请以课程报告及冻结版本的交付说明为准。
