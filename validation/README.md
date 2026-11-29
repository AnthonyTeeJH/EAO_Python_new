# Solver team 的 CEC2014 與隨機抽樣題庫驗證

## 一次實驗的三種驗證

舊版固定抽樣題庫已搬入：10D／30D 各 30 題，使用當時的 `validation/comp_problem.dll` 計算原始 composite objective，搭配同一套歷史參考演算法結果。`--suite sampled` 讀取這兩套已保存題庫。

在 PowerShell 設定要驗證的實驗後，依序執行三個指令：

```powershell
cd D:\EAO_new
$experiment = "results\exp_2026-11-03_13-51-57"

py -3.15 -m src.benchmark run --experiment $experiment --suite sampled --dimension 10 --workers 2
py -3.15 -m src.benchmark run --experiment $experiment --suite sampled --dimension 30 --workers 2
py -3.15 -m src.benchmark run --experiment $experiment --suite cec2014 --dimension 30 --workers 2
```

把 `$experiment` 換成其他實驗資料夾即可驗證另一組 team。每個 solver 對每題執行 30 次；7 個 solver 每套共 6,300 次完整最佳化。10D 每次名目預算 30,000 FE，30D 每次 100,000 FE。三套完整驗證共 18,900 次最佳化。

輸出會分開放在原實驗底下：

| 驗證內容 | 輸出目錄 |
|---|---|
| 隨機抽樣題庫 10D | `benchmark/sampled_10D/` |
| 隨機抽樣題庫 30D | `benchmark/sampled_30D/` |
| CEC2014 30D | `benchmark/cec2014_30D/` |

完成後會自動選出每題 mean 最低的代表 solver，與該 suite／維度的參考結果作 Wilcoxon rank-sum 比較，並在 `comparison/` 輸出 `comparison_table.csv`、`representative_solvers.csv`、各 team 大小的檢定細節與勝／平／負統計。

`comparison_table.csv` 的各參考演算法欄顯示 mean(std) 與符號：**`+` 表示 solver team 顯著勝出，`=` 表示無顯著差異，`-` 表示 solver team 顯著落敗**。最後一欄是 representative solver 的 mean(std) 與 solver 編號，最後一列依 **`+/=/-`** 統計。使用雙尾 rank-sum、alpha=0.05、ddof=0，沒有多重比較校正。

中斷後，在對應原指令加上 `--resume`：

```powershell
py -3.15 -m src.benchmark run --experiment $experiment --suite sampled --dimension 30 --workers 2 --resume
```

只重新產生比較表：

```powershell
py -3.15 -m src.benchmark compare --results "$experiment\benchmark\sampled_30D"
```

少量測試可指定題號、次數與預算，並指定另一個輸出目錄：

```powershell
py -3.15 -m src.benchmark run --experiment $experiment --suite sampled --dimension 10 --functions 1 2 --runs 2 --budget 1000 --workers 2 --output results\sampled_smoke --no-compare
```

隨機題庫與對應 ref. algo. 結果的來源／SHA256 保存在各自的 manifest；執行不需要讀取舊 `EAO` 資料夾。歷史結果的 seed／FE 預算沒有記錄，無法由檔案證實完全相同。新的逐次紀錄會保留實際 FE 次數，現有 Solver 的整批世代評估可能超過名目預算。

## CEC2014 原有操作

從實驗的 `rounds_summary.json` 依輪次讀取每輪的 `best_solver_gene`。即使兩輪 gene 相同，也保留兩個 team 成員，與舊版 team 大小的定義一致。

在 PowerShell 切到專案目錄後執行：

```powershell
cd D:\EAO_new
py -3.15 -m src.benchmark run --experiment results\exp_2026-11-03_01-18-08 --dimension 10 --workers 2
```

預設每個 solver 跑 F1–F30，每題各自執行 30 次。7 個 solver 共 6,300 次完整最佳化；10D 的名目評估預算是每次 30,000 FE，30D 是 100,000 FE。要跑 30D，把上面指令的 `--dimension 10` 改為 `--dimension 30`。

`--workers` 預設為 2；CLI 會在 NumPy 載入前把每個程序的 OpenBLAS／MKL／OpenMP 執行緒數限制為 1。它不讀取訓練用 `default_config.py` 的 worker 數，也不更動訓練設定。每個 solver／題目／run 都有獨立、可重現的 seed，與排程順序無關。

完成後會自動比較既有參考結果；`--no-compare` 可只產生 benchmark 結果。比較需要 NumPy、SciPy；執行 solver 使用專案既有依賴。CEC2014 使用一起搬入的舊版 Windows 64 位元 DLL 與 input data，不需要安裝 CMA-ES、pyade 或重跑參考演算法。

## 結果位置與續跑

預設輸出在原實驗的 `benchmark/cec2014_10D/` 或 `benchmark/cec2014_30D/`：

- `manifest.json`：原實驗路徑與 SHA256、team genes、維度、FE 預算、seed、題目與重複次數。
- `results.jsonl`：每次完成立刻寫入的逐 run 紀錄，用於中斷後續跑。
- `records.json`、`summary.json`：逐 run 結果與完成狀態；紀錄實際 FE 次數及執行時間。
- `benchmark_adv_N_result_no_archive_10D.pickle`：每位 solver 的舊版相容格式，30 題 × 30 次；僅完整完成此規模時輸出。
- `comparison/`：各 team 大小的比較、每題選中的 solver、各 baseline 的勝／平／負，以及實驗背景資料。

在原指令後加上 `--resume` 可續跑已完成的 tasks：

```powershell
py -3.15 -m src.benchmark run --experiment results\exp_2026-11-03_01-18-08 --dimension 10 --workers 2 --resume
```

續跑必須沿用相同 genes、維度、題目、run 數、seed、預算和輸出目錄；worker 數可以調整。既有輸出不會被默默覆蓋。想用另一組設定，請用 `--output` 指定新的目錄。Ctrl+C 會保留已完成的 run，未完成的 run 下次重跑。

只重新比較，不再執行 solver：

```powershell
py -3.15 -m src.benchmark compare --results results\exp_2026-11-03_01-18-08\benchmark\cec2014_10D
```

若要先做少量驗證，可使用獨立輸出目錄：

```powershell
py -3.15 -m src.benchmark run --experiment results\exp_2026-11-03_01-18-08 --functions 1 17 --runs 2 --budget 1000 --workers 2 --output results\benchmark_smoke --no-compare
```

這是短程測試，不能當成論文的 30 × 30 正式結果。

## 與舊版一致的比較定義

CEC2014 的值統一使用 **error = f(x) − 100 × 題號**，越低越好。對 team 大小 k=1…S，每題只考慮前 k 輪的 solver，選出該題重複實驗平均值最低的成員，使用該成員整列結果作代表；不是每一次 run 各挑最小值，也不把所有 solver 的 runs 混成一列。

沿用舊版 `data_analysis.ipynb` 與 `significant_test.py`：兩尾 Wilcoxon rank-sum（`scipy.stats.ranksums`）、alpha=0.05、標準差 ddof=0、沒有多重比較校正。`+` 表示 team 顯著較好，`=` 表示未達顯著差異，`-` 表示 team 顯著較差。若不是正式的 30 次實驗，統計檢定依舊版截取兩邊前 min(n_team, n_reference) 次。

## 搬入的參考結果

`validation/reference_results/cec2014/` 包含舊版 `EAO/Results/benchmark_result/` 的 CMA-ES、ES、SGA、L-SHADE、JHSolver，每種都有 10D、30D，總共 10 個 pickle。每檔都是 30 題 × 30 次，複製後驗證 SHA256；來源與格式記在同目錄 `manifest.json`。只複製結果，原始檔保留在 EAO。

歷史 pickle 沒有記錄當時 seed 與 FE 預算，所以無法由這些檔案證實預算完全相同；比較輸出保留此註記。新版仍使用現有 Solver 的整批世代評估方式，實際 FE 可能超過名目預算，逐 run 紀錄會保留真實次數；這次搬移沒有變更該演化行為。
