[雙溪 Shuangxi](README.md)　·　[English](README.en.md)

# 版本紀錄 · Changes

## V5 研究版 · Research build

V5 是實驗引擎的名稱。複測時請用 `git rev-parse HEAD` 報告實際版本。

- 加入可核對的第五版來源。`build.py --profile v5` 在同層版上加入小批次 gate/up、MXFP4 down、CPU 輸入傳遞及專家換入交接。保留原有兩條建置路徑。
- 同一支第五版程式有 `stock`、`narrow`、`narrow-usm` 和 `audit`。預設模式為 `narrow`。所有配置預設用 Balanced。舊版 API 模型名稱保持不變。
- 發布[逐題數據](benchmarks/README.md)、[實驗限制](docs/ENGINE.md)、離線檢查、互動頁面、本機串流量測和反向次序比較工具。
- B2 留作實驗對照，未納入啟動選項。第五版在一般工作量的速度下限、完整數值一致性和跨機穩定性仍待確認。

V5 ships verified source overlays, four runtime modes, the original two profiles, a reproducible evidence report, a loopback client and a negative result from an experimental dispatch policy. Existing model IDs remain available. The build profile name is independent of any Git tag. Cite the exact commit when reproducing.

## Balanced 頻次表 · [347f387](https://github.com/piging1885-max/Shuangxi/commit/347f3873e817f5fb1ff75f57eaf9008320ae42e3)

兩套早期配置改用實測的 [Balanced](profiles/README.md) 表。保留 `--expert-preset maya` 和自訂表入口。

The measured expert placement became the default. The original upstream table remains selectable.

## 最初公開版 · [40e145b](https://github.com/piging1885-max/Shuangxi/commit/40e145b6e98ed3b85709ae3bd17a263b68f87690)

提供 `parallel`、`layered`、建置與啟動工具、[早期實測](docs/HISTORY.md)和授權聲明。

The initial public tree includes both two-card layouts, their tooling and the first set of measurements.
