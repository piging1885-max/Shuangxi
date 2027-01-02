[雙溪首頁](../README.md)　/　[建置與啟動](../BUILD.md)　/　[引擎設計](../docs/ENGINE.md)

# 可以自己驗的成績單

最容易看出問題的地方在 [v5.csv](v5.csv) 的 **R02、R06**。同一道 Unix 題，同樣的種子，兩次都答對選項。第二次每秒多生成約 1 個 token，思考量卻從 1,481 增加到 4,270 tokens，整題多等 **119.528 秒**。所以這裡同時報告速度、時間、長度和驗收結果。

所有命令均從倉庫根目錄執行。以下三件事可以各自完成。

| 你想驗的事 | 入口 | 需要什麼 |
| --- | --- | --- |
| 數字算得對嗎？ | [用原始讀值重算](#offline) | Python 3.10+ |
| 自己跑會怎麼樣？ | [公開試題與量測](#collect) | 第五版、模型、兩張卡 |
| 每個受測運算都算出相同結果嗎？ | [逐位比對](#diagnostics) | 同一支第五版執行檔，另用診斷模式 |

<a id="offline"></a>
## 重算歷史數字

```bash
python3 -IB reproduce.py --details
python3 -IB reproduce.py --html shuangxi.html
```

第一行核對校驗清單，再檢查欄位、次序、時間關係、排除條件、成對資料與數值檢查覆蓋範圍。第二行產生離線互動頁面，全部圖和資料都在同一個檔案裡。檔案同名但內容不同時，請換一個輸出名稱。這兩行都不會啟動模型。只有明示 `--fetch-sources` 才會下載上游來源。

| 檔案 | 資料單位 | 可以核對的事 |
| --- | --- | --- |
| [long-answer.csv](long-answer.csv) | 4 次第五版長答 | 自主與控制條件各一對，DSpark 接受量、等待正文與完成時間 |
| [v5.csv](v5.csv) | 9 題先導 + 7 次重複 | 各題吞吐量、思考量、前綴重用、啟動和干預 |
| [pairs.csv](pairs.csv) · [dispatch.csv](dispatch.csv) | 4 次 B2 對照、兩層各兩組計數 | [為何保留第五版](../docs/ENGINE.md#b2) |
| [projections.csv](projections.csv) · [transfers.csv](transfers.csv) | 72 種投影條件、4 段傳輸 | 逐位檢查的範圍及比較數 |
| [timings.csv](timings.csv) | 15 筆早期測試 | [32K、繁中長答、分層版百萬輸入](../docs/HISTORY.md) |

表格來自單台雙 B60 工作站。保留計時、計數與檢查結果，剔除私人對話、生成全文、裝置識別與內部路徑。公開資料可重算數字。內容評語和序列一致性是當次觀察，讀者無法從長度或表格獨立證明原始文字的正確性。

### 計時方法

| 欄位 | 定義 |
| --- | --- |
| `load_s` | 每次新程序啟動至就緒。獨立記錄，未加進請求時間 |
| `first_s` | 送出請求到第一個非空回傳，通常還在思考 |
| `body_s` | 從送出到第一段正文。早期未記錄時留白 |
| `wall_s` | 從送出到這份回答結束，含讀題、思考與正文 |
| `output_tokens` | 完整生成量，含思考。`reasoning_tokens` 是其中的思考部分 |
| `body_chars` | 正文的 Unicode 字元數，和 token 數分開 |
| `decode_ms` / `backend_ms` | 客戶端解碼區間與獨立後端計時，毫秒 |
| `check` | `pass` 通過該題規則，`review` 需人工核讀，`partial` 部分符合，`intervened` 有干預 |

單題解碼為 **(output_tokens − 1) × 1,000 ÷ decode_ms**。第一個 token 在開始計時時已經出現。16 答中 15 答有有效區間，客戶端與後端相差最多 7.947 ms。`first_s`、`body_s` 和 `wall_s` 四捨五入到毫秒，優先使用單獨保留的 `decode_ms`。兩份成對計時表以 **(output_tokens − 1) ÷ (wall_s − first_s)** 復算所報三位小數。早期多輪數據按[總時間加權](../docs/HISTORY.md)。

### 第五版的兩種長答實驗

![兩組長答的等待與完成時間](../docs/timeline.svg)

共同條件為 1214 Huihui UD-IQ3_XXS、分開儲存的 Q6_K Engram、DSpark XS2、兩卡同層、Balanced、Max、1,048,576 容量、54 token 輸入、溫度 1、種子 19174。一次只生成一份回答。比較的是第五版裡的 `stock` 和 `narrow`。

| 模式 | DSpark 接受 / 提出 | 思考 / 總輸出 | 正文字元 | 解碼 tok/s | 等正文 | 整份耗時 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 自主 stock | 1,846 / 2,220 | 4,107 / 4,813 | 1,161 | 16.903 | 262.779 s | 287.223 s |
| 自主 narrow | 2,437 / 3,326 | 4,760 / 5,559 | 1,417 | 21.485 | 237.985 s | 261.204 s |
| 固定 stock | 2,833 / 3,377 | 6,124 / 7,238 | 1,914 | 17.150 | 378.424 s | 424.509 s |
| 固定 narrow | 2,833 / 3,377 | 6,124 / 7,238 | 1,914 | 21.650 | 301.823 s | 336.802 s |

自主調度時，語意和長度都可能改變。這一對的正文提早 24.794 秒，答完提早 26.019 秒。實測者讀到的提醒更貼近操作步驟，另有兩個替代方案只出現在前一答。無法據此宣稱整體品質相同。

控制組第二輪重用了第一輪 **12,517 筆調度計時**，主模型照常驗證。當次生成序列相同，兩份解答仍有相同的可疑細節。`stream_match` 是當次序列核對結果。這一對答完提早 87.707 秒。倉庫不附歷史計時帶，也沒有在日常入口啟用重播。[控制實驗的設計與侷限](../docs/ENGINE.md)

### 先導與重複組

這一輪另用 `narrow-usm`。同一次開機、同一個編譯檔，Max 100，保留預設 DSpark 和防重複規則。每答都起新引擎，前綴重用 0。作業系統和硬碟快取未刻意清空。輸入範圍 54～907 tokens，啟動中位數 51.248 秒。沒有在這一組測百萬輸入。

- **P01～P09**　9 題中 7 題通過預先定義的客觀條件，只有 P07 達到 20 tok/s。P03 的最終格式符合，途中曾有兩次重複懲罰及一次強制結束思考。儘管最後收到 `stop`，仍排除常態速度和品質通過數。保留原列，另補完後面六題。P09 達 22.901 tok/s，交代了主要數字和上線風險，但複驗計畫未完整涵蓋交換先後及重複測量，列為部分符合。
- **R01～R07**　依序為 `phone unix edit phone edit unix phone`，3 道題共 7 答。兩次 Unix 選項與兩次三檔改動均通過指定規則。三次手機題的主要結論一致，資料清除提醒和替代方式有差異，保留人工檢閱標記。不能把 7 答當成 7 道獨立未見題。

| 重複題 | 次數 | 中位數 tok/s | 範圍 tok/s |
| --- | ---: | ---: | ---: |
| 舊手機長答 | 3 | 21.587 | 21.433～21.703 |
| Unix | 2 | 21.473 | 20.968～21.978 |
| 三檔改動 | 2 | 21.053 | 20.709～21.396 |
| 全部重複作答 | 7 | 21.433 | 20.709～21.978 |

表中的中位數是各次速率的中位數。只代表這批題。更早的同版 Unix 測試也出現過一次約 12.17 tok/s 的停頓，沒有混入這組。這些資料尚不足以估計日常穩定下限，或宣稱長期無品質損失。

<a id="collect"></a>
## 在自己的機器上複測

### 先準備試題

公開包中有五題原合成題和一道新寫的手機示例。可選的五份公開題庫檔案另提供六題。組題規則和判分參見 [suite.py](suite.py)，[固定資料來源](datasets.json)包含版本和逐檔 SHA-256。下列選題只能用於回歸檢查，沒有執行任何完整榜單。

| 任務 ID | 來源或輸入 | 這次判什麼 |
| --- | --- | --- |
| `logic`、`cs`、`statistics`、`unix` | [TMMLU+](https://huggingface.co/datasets/ikala/tmmluplus) 邏輯第 49、計算機第 118、統計第 91、計算機第 77 筆 | 不含標頭，第一筆編為 1。要求至少兩行，末行含指定答案。解說仍需人工核讀 |
| `predict` | [CRUXEval-O](https://github.com/facebookresearch/cruxeval) `sample_466` | 比對 Python 常值 |
| `format` | [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval) `1897` | 本地規則檢查英文逗號和至少十處單星號強調。另查有無中途干預 |
| `tool` | [合成工具任務](workloads.json) | 函式名與參數的 JSON。沒有呼叫外部工具 |
| `boundary`、`edit` | [合成修補題](workloads.json) | 在限制的語法與指定輸入上檢查 AST 和結果。工具不執行模型產生的程式碼 |
| `ledger` | [修訂帳目](workloads.json) | 三筆有效數量、合計、鍵順序及整數型別 |
| `memo` | [合成上線建議](workloads.json) | 人工檢查數字、上線結論、證據缺口、複驗、回退 |
| `phone-demo` | [新寫的手機問題](workloads.json) | 人工檢查事實、資料保護、可行替代和不確定性。與歷史 `phone` 題不同，請另列結果 |

```bash
python3 -B benchmarks/suite.py
python3 -B benchmarks/probe.py edit
```

第一行列出內建試題。第二行預覽請求，不需要服務。外部題庫只在下列第一行主動下載，請先查看各自條款。放在未使用的新目錄。使用時再次核對雜湊。

```bash
python3 -B benchmarks/suite.py --fetch ../sx-data
python3 -B benchmarks/suite.py --data ../sx-data
python3 -B benchmarks/probe.py unix --data ../sx-data
```

### 真的送出一題

先依[建置指南](../BUILD.md#serve)啟動第五版 `narrow`，使用預設 Balanced、獨立測試程序及回環埠。在另一個終端機進入雙溪根目錄。以下每一行有 `--send` 的指令會實際跑一題。準備比較時，每次送題都要用新啟動的引擎，等待就緒後再送。

```bash
mkdir -p results
python3 -B benchmarks/probe.py edit --send --show-answer --out results/edit-B.json
```

如果服務要求金鑰，使用 `--auth`。只會讀環境中 `MAYA_API_KEY` 的第一組金鑰，傳給指定的本機回環埠。`--port` 預設 8095。不要對共用或不認識的服務使用。`--show-answer` 只在終端機列印正文。`--out` 限新檔案，寫入數字、模式、檢查結果與摘要，不含題目、回答或思考原文。

**先看這些欄位。**

1. `model` 和 `task` 應符合預期。客戶端先核對 `/v1/models` 的名稱、載入狀態與 1M 容量。只接受預設 Balanced 的第五版 ID。`workload_sha256` 涵蓋除模型 ID 外的請求內容。
2. `flags` 正常為空，`stop` 應是 `stop`。在生成前後各取上游 [Prometheus 計數器](https://github.com/mw00/MayaEngine/blob/a47693dba72018486d0ead05cc4243b8ca73ea85/serve/server.py)的差值。`intervention_check=no_event` 代表該段未記錄到事件。`intervened` 代表有事件，`unknown` 表示資料不足、額外請求、計數矛盾或未回到空閒。後兩者都保留紀錄並留空速率。請勿停用預設防重複規則。沒有記到事件仍需審核內容。
3. `stream_tps` 從第一個非空文字片段量到串流 `[DONE]`，含本機傳輸，`engine_tps` 只保留服務有回報的讀值。新工具用 `reasoning_chars` 表示推理字元數，歷史資料的 `reasoning_tokens` 來自當時的計數器。兩種單位不能換用。
4. `rules=pass` 表示規則通過。`review` 需要閱讀，`fail` 或 `unscored` 需要查原因。缺少思考或正文、被截斷、取消、前綴重用、干預和未確認狀態均不能當乾淨的計時樣本。工具發現這些註記或規則失敗會結束為 2。連線、檔案或串流不完整等錯誤則會報錯退出。保留失敗，記下發生在哪一步。

探針使用 Max、單一使用者訊息、預設停止規則和每題固定的種子，不另設短輸出上限。`phone-demo` 溫度 1，其他題 0。請勿加入自己的系統提示或平行工作。用 `--mode narrow-usm` 對應 16 答組，用 `--mode stock` 對應第五版的對照路徑。客戶端參數須和啟動時的 `--v5-mode` 一致，不會替你切換引擎。

### 讓兩版輪流先跑

選定一題、同一個編譯檔、同一份權重與專家表。A 為 `stock`，B 為 `narrow`。先做同版重複觀察自然變異，再依預先排好的 AB、BA 順序比對。下列四行是四次**分開**量測，每行前請先在服務端切換到該行模式，重新啟動，等到就緒。切換前等上一輪結束和兩卡顯存釋放。不要一次貼上整段。

| 順序 | 服務端 | 客戶端逐條執行 |
| --- | --- | --- |
| 第一對 A | `--v5-mode stock` | `python3 -B benchmarks/probe.py edit --mode stock --send --show-answer --out results/stock-1.json` |
| 第一對 B | `--v5-mode narrow` | `python3 -B benchmarks/probe.py edit --mode narrow --send --show-answer --out results/narrow-1.json` |
| 第二對 B | `--v5-mode narrow` | `python3 -B benchmarks/probe.py edit --mode narrow --send --show-answer --out results/narrow-2.json` |
| 第二對 A | `--v5-mode stock` | `python3 -B benchmarks/probe.py edit --mode stock --send --show-answer --out results/stock-2.json` |

四份檔案就緒後離線執行下列命令。

```bash
python3 -B benchmarks/compare.py results/stock-1.json results/narrow-1.json results/narrow-2.json results/stock-2.json
```

工具按輸入順序每兩筆成一對，統一以 B 相對 A 計算。解碼欄為百分比，秒數為 B 減 A，正值代表等得更久。另列總輸出、思考字元、正文字元、規則和正文摘要是否相同。若工作內容、種子、輸入數或快取條件不符，請保留原紀錄並查明原因。同樣的提示和種子仍可能產生不同長度或內容。這只能比較實際使用經驗，無法自行證明內部運算量一樣。

### 什麼時候能稱為進步？

- **先量自己。** 在相同環境先做 A 對 A。記錄每次啟動、讀題、等正文、完成、輸出量和終止原因。若同一版就有裝置重設或完整數值分歧，停止該輪的因果判定。
- **再量差異。** 交錯順序重複，保留單筆和失敗。比較兩種順序是否同方向，差距是否超過同版波動。若只有一對，稱為單次觀察。相同的正文摘要也無法證明推理過程和所有內部數值相同。
- **獨立驗收品質。** 看完匿名的兩份正文再揭露條件。記下正確性、限制遵循、推理完整度、警告、替代方案與重要遺漏。把思考量和長度當作變化線索。任何可重現的關鍵退步都需要先解釋與修正。沒有發現退步，也僅限於已驗過的案例。
- **保留新的題目。** 公開的題目適合找回歸。用不同、事先未拿來調參的題目另驗泛化。短對話、長輸入、長期穩定性分開報告。不要把七次重複的中位數寫成速度保證。

<a id="diagnostics"></a>
## 雙卡數值診斷

用同一支第五版程式，另起 `--v5-mode audit --serve`。啟動器會顯示一行包含暫存診斷檔位置的命令。服務就緒後，在另一個終端機送題。

```bash
python3 -B benchmarks/probe.py edit --mode audit --send
```

等請求完成，**在伺服器退出前**，從雙溪根目錄執行啟動器列出的 `python3 -B benchmarks/audit.py` 那一行。診斷檔隨程序退出移除。只分享數字，不要上傳該檔。診斷多算一份對照，速度欄位一律留空。

一次短題未必用到所有型別。工具讀單一程序累計的 `SXGE`、`SXMX`、`SXBUS`，同一條件只取最近計數。退出 2 並列出缺少的條件表示只覆蓋了一部分。可在同一診斷程序繼續送其他公開題。若出現差異、重設、呼叫數和檢查數不符或生成失敗，停止該次驗收。不能以最後一筆成功計數覆蓋錯誤。

歷史診斷依序使用兩次時鐘題和兩次程式題，兩者交替。這批和上面的長答計時分開。

- GPU 0、1 各有 6 種投影條件，每種涵蓋 1～6 個位置，合計 72 格。`ggml_type` 11、16、17、18、22 是 gate/up 的 Q3_K、IQ2_XXS、IQ2_XS、IQ3_XXS、IQ2_S。39 是 down 的 MXFP4。共核對 **3,614,098,432** 個投影值，觀察範圍內差異為 0。
- 32,682 次 CPU 輸入傳遞，各列 5,120 個 FP32 值。實際核對 80,657 列，共 **412,963,840** 個值。一個呼叫可能涉及多列或沒有要給 CPU 的列。
- 此處看的是局部運算和傳輸。在另一個更嚴格的同版對照曾觀察到[完整詞彙得分分歧及 GPU 事件](../docs/ENGINE.md)。完整端到端的位元可重現性仍未建立。

[提交可重算的結果](../CONTRIBUTING.md)　·　[回首頁](../README.md)
