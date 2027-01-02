[雙溪首頁](README.md)　/　[English quick start](README.en.md)　/　[跑同一題](benchmarks/README.md)

# 從乾淨目錄到第一份回答

| 你現在有什麼 | 能做到哪一步 | 成功時會看到 |
| --- | --- | --- |
| Python 3.10 以上 | [核對數據](#verify) | 16 次啟動、各題耗時與排除原因 |
| 加上網路或固定版上游原始碼 | [重建三套原始碼](#source) | 各組的來源 SHA-256 |
| Linux、oneAPI、CMake 和 Ninja | [編出引擎](#compile) | `shuangxi-ds4` 與對應的 oneMKL 程式庫 |
| IQ3、Engram 和 DSpark | [檢查索引](#weights) | 48,529 個張量通過檢查 |
| 兩張空閒的 B60、足夠的 RAM 與 NVMe | [啟動服務](#serve) | 模型識別正確，收到包含正文的完整串流 |

這個版本針對 **Linux x86-64、兩張 24 GB B60 與 192 GB 級主記憶體**。採文字模式，單一模型、單一請求。下方指令不需要更動 BIOS 或常駐服務。長時間推論前請先閱讀[穩定性紀錄](docs/ENGINE.md)。完整推論會同時吃掉大量 RAM、顯存和磁碟頻寬，請在獨佔的測試環境操作。

<a id="verify"></a>
## 1　先確認拿到完整版本

從一個新的父目錄開始。保留 `git rev-parse HEAD` 印出的版本號，之後可以在另一份新的 checkout 用 `git checkout --detach` 回到同一版。若你已經取得倉庫，跳過前兩行。

```bash
git clone https://github.com/piging1885-max/Shuangxi.git
cd Shuangxi
git rev-parse HEAD
python3 -IB reproduce.py --details
python3 -IB reproduce.py --html shuangxi.html
python3 -IB -m unittest discover -s tests
```

開啟 `shuangxi.html` 就能離線切換各組計時。Windows 可把 `python3` 換成 `py -3`。測試只用標準函式庫，其中一項會在暫時的本機回環埠送出合成串流，不連外。`SHA256SUMS` 列出同版受追蹤檔案的 SHA-256，清單本身除外。這份檔案可抓到本機內容變更。要驗證來源，請另外核對倉庫與 commit。請保留 LF 換行。

下列指令只下載固定版本的七份小型來源，驗證後在暫存目錄執行上游的 Intel 轉換工具，最後核對三組結果。已有固定版上游的人可直接使用第 2 步的本機指令。

```bash
python3 -IB reproduce.py --fetch-sources
```

預期末段包含下列字串。

```text
v5 verified 5 source files and 4 headers
Bundle SHA-256: 84d68d3d412ae07718c043a41425f672c7190f56dc83d34d4c1886d41520d1b6
All source bundles verified. No compilation or inference was performed.
```

<a id="source"></a>
## 2　固定上游與建置位置

接下來使用 Linux Bash，在同一個終端機內逐段操作。從雙溪倉庫根目錄開始，工作目錄建在倉庫旁，路徑不要有空白。`mkdir` 若報已存在，請另選新的 `WORK`。任一步失敗就先看[疑難排解](#help)，避免沿用不完整的產物。

```bash
SX="$PWD"
WORK="$(dirname "$SX")/shuangxi-work"
MAYA="$WORK/maya"
BUILD="$WORK/build"
ENGINE="$WORK/v5"
PIN=a47693dba72018486d0ead05cc4243b8ca73ea85
mkdir -m 700 "$WORK"
git clone --filter=blob:none --no-checkout https://github.com/mw00/MayaEngine.git "$MAYA"
git -C "$MAYA" checkout --detach "$PIN"
git -C "$MAYA" rev-parse HEAD
python3 -IB "$SX/reproduce.py" --source "$MAYA"
```

上游版本為 [MayaEngine a47693d](https://github.com/mw00/MayaEngine/tree/a47693dba72018486d0ead05cc4243b8ca73ea85)。請核對 `HEAD` 與 `PIN` 相同。建置需要完整上游，含共用程式、標頭、Python 服務與工具。步驟 1 的七份小型來源僅夠檢查雙溪修改。

[build.py](build.py) 先核對經 Intel 轉換後的三個 GPU 檔和原始 CPU 檔。`parallel` 套用 `common → parallel`，`layered` 套用 `common → layered`，`v5` 套用 `common → parallel → v5` 並修改 `ds4_main.cpp`。各階段摘要都在 [sources.json](sources.json)。不要在上游 CUDA 原始碼直接套用這幾份 patch。選用的 IQ3 配置沒有載入 LoRA。

<a id="compile"></a>
## 3　編譯第五版

實測環境使用 IntelLLVM 2026.2.1、oneMKL 2026.2、CMake 4.2.3、Ninja、Release 和 Battlemage G21 預先編譯。上游需要 CMake 3.24 以上。先備妥 Intel GPU 驅動、Level Zero、oneAPI DPC++/C++、oneMKL、oneTBB，依安裝方式載入 oneAPI 環境。確認 `MKLROOT` 存在，`sycl-ls` 中可見兩張目標卡，且在 Level Zero GPU 順序中為 0、1。若有內顯，先確認實際列舉順序。

```bash
icpx --version
cmake --version
ninja --version
sycl-ls
test -d "$MKLROOT"
cmake -S "$MAYA" -B "$BUILD" -G Ninja \
  -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_SYCL=ON -DMAYA_ENABLE_CUDA=OFF -DMAYA_ENABLE_HIP=OFF \
  -DMAYA_BUILD_TESTS=OFF -DMAYA_NATIVE_EXPERTS=ON -DMAYA_SYCL_ONEMKL=ON \
  -DMAYA_DS4_SYCL_TARGETS=intel_gpu_bmg_g21 -DMAYA_SYCL_GLM_SPLIT=per_source
cmake --build "$BUILD" --target maya-ds4 --parallel 2
test -f "$BUILD/libmaya-onemkl.so"
python3 -B "$SX/build.py" --source "$MAYA" --build "$BUILD" \
  --profile v5 --out "$ENGINE"
```

雙溪從可信任建置樹的 `ninja -t commands maya-ds4` 擷取編譯與連結規則。第五版重編五個檔案，較早的兩版各四個。修改後的 CPU 物件放在原靜態程式庫前。請讓 `shuangxi-ds4`、`libmaya-onemkl.so` 和 `shuangxi.profile` 留在同一目錄。

<details>
<summary>只看修改後的原始碼、做語法檢查，或另建舊版</summary>

```bash
python3 -B "$SX/build.py" --source "$MAYA" --build "$BUILD" \
  --profile v5 --prepare --out "$WORK/read-v5"
python3 -B "$SX/build.py" --source "$MAYA" --build "$BUILD" \
  --profile v5 --syntax --out "$WORK/syntax-v5"
python3 -B "$SX/build.py" --source "$MAYA" --build "$BUILD" \
  --profile parallel --out "$WORK/parallel"
python3 -B "$SX/build.py" --source "$MAYA" --build "$BUILD" \
  --profile layered --out "$WORK/layered"
```

只執行需要的命令。工具要求新的輸出目錄以免蓋到舊產物，也拒絕在上游、其建置目錄或雙溪倉庫內輸出。`--prepare` 只寫來源，`--syntax` 不連結。切換舊版時把 `ENGINE` 指向已建好的相應目錄，啟動時省略 `--v5-mode`。

</details>

<a id="weights"></a>
## 4　準備權重與 Python 環境

[weights.json](weights.json) 列出兩種佈局下可能用到的 11 個檔案、大小和 SHA-256。**選一種佈局，另加同一組 DSpark。** 請依發布者條款取得模型。把現有檔案所在的唯讀目錄傳給工具即可，無須複製或合併 GGUF。

| 佈局 | 主體 | Q6_K Engram | 用途 |
| --- | --- | --- | --- |
| A | [Huihui UD-IQ3_XXS](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-abliterated-GGUF/tree/7b26e8940a3041b479f1d328ab4450b42e79fd92/unsloth/UD-IQ3_XXS) 第 1～7 片，共約 367.6 GiB | 第 7 片已包含 | 從零取得時檔案較好管理 |
| B | 上述第 1～6 片，約 217.4 GiB | [Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/tree/44a69fda788a7faacb54b71e49fdbe35244bcbaa/Maya-XS) 第 4、5 片 | **公開成績使用這組** |

[DSpark 草稿](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/tree/44a69fda788a7faacb54b71e49fdbe35244bcbaa/dspark) 要同時取得 `dspark-xs2.json` 和 `dspark-xs2.bin`，合計約 4.25 GB。含草稿時請預留約 400 GB 給模型本身，另外留出下載與編譯空間。兩個分表和單一第 7 片的索引形狀相符，未獨立證明所有內容完全相同。

以下建立隔離的 Python 環境，安裝[固定版上游的執行依賴](https://github.com/mw00/MayaEngine/blob/a47693dba72018486d0ead05cc4243b8ca73ea85/setup.py)。使用既有環境時可跳過建立與安裝。套件相依範圍依上游，未鎖定所有間接依賴。

```bash
python3 -m venv "$WORK/venv"
source "$WORK/venv/bin/activate"
python3 -m pip install numpy jinja2 regex pyyaml tqdm requests pillow psutil 'jsonschema>=4.18,<5'
```

把以下變數換成實際目錄。佈局 A 保留空陣列。佈局 B 取消最後一行註解，指向只放上述兩片表的目錄。

```bash
MODEL="$WORK/weights/UD-IQ3_XXS"
DRAFT="$WORK/weights/dspark"
TABLE_ARGS=()
# TABLE_ARGS=(--split-engram "$WORK/weights/tables")
```

## 5　先驗檔，再載入

以一般 Linux 使用者執行。第一次建議全檔驗證，會順序讀完所有選用的權重。日後同一組未變動檔案可省略 `--hash-weights`，仍會核對檔名、大小和草稿清單。

```bash
python3 -B "$SX/run.py" --source "$MAYA" --engine "$ENGINE" \
  --model "$MODEL" --drafter "$DRAFT" "${TABLE_ARGS[@]}" --hash-weights
```

產生索引時把第 8～28 層兩類 Q8_0 矩陣的前兩個單位維度去掉，共 42 筆。只動暫存索引。原始權重、位移和位元組數維持不變。檢查包含兩張 Q6_K 表、草稿與總共 48,529 個張量，再執行引擎的 `--pack-info`。看見 `Pack check complete. No inference was requested.` 表示這一步結束。

<a id="serve"></a>
## 6　啟動與對話

兩張卡需要同時空閒。先開一個終端機執行下方命令，等候服務就緒。預設僅聆聽 `127.0.0.1:8095`。若自己設了 `MAYA_API_KEY`，後續請求需依上游規則帶認證。不要把金鑰寫進請求範例或公開紀錄。

```bash
python3 -B "$SX/run.py" --source "$MAYA" --engine "$ENGINE" \
  --model "$MODEL" --drafter "$DRAFT" "${TABLE_ARGS[@]}" \
  --v5-mode narrow --serve
```

同機瀏覽器開啟 `http://127.0.0.1:8095/`。或在另一個終端機用相容 API。第二段的模型名稱適用於預設第五版 `narrow`，換模式請照第一段列出的 ID。這是連線示例，定量比較另用[測試客戶端](benchmarks/README.md)。

```bash
curl -fsS http://127.0.0.1:8095/v1/models
curl -fsS -N http://127.0.0.1:8095/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-1214-shuangxi-v5-narrow","messages":[{"role":"user","content":"請用繁體中文解釋記憶體容量和頻寬有何不同。"}],"reasoning_effort":"max","temperature":0,"stream":true}'
```

### 同一支第五版執行檔的四種模式

| `--v5-mode` | 作用 | 預設模型 ID 尾段 |
| --- | --- | --- |
| `narrow` | 日常自主調度。小批次投影和 CPU 輸入寫回 | `v5-narrow` |
| `stock` | 沿用第五版雙卡與換入設定，關掉上面兩種改動 | `v5-stock` |
| `narrow-usm` | 在 narrow 上再設定 `SYCL_USM_HOSTPTR_IMPORT=1`，對應 16 答的啟動條件 | `v5-narrow-usm` |
| `audit` | 加算對照並記錄診斷計數，請勿用來測速 | `v5-audit` |

舊版模型 ID 為 `deepseek-1214-shuangxi-parallel` 和 `deepseek-1214-shuangxi-layered`。每次只跑一支。完成後在伺服器終端機按 Ctrl+C，等程序退出、兩卡釋放顯存，再換另一組。結束會清掉這次的暫存索引與診斷紀錄。`--port` 可改本機埠。

### 選擇專家頻次檔

三種引擎預設使用[雙溪 Balanced](profiles/README.md)，啟動時印出 `Engine`、`Expert placement`。改成 `--expert-preset maya` 可用上游表，或指定 `--expert-profile /path/to/counts.bin` 使用自己的 40 × 384 筆小端序 uint32 計數。內建表查 SHA-256，自訂表只查長度。三者均以 `--profile-readonly` 使用。第五版非預設表的 ID 另外加上 `-maya` 或 `-custom`。

<a id="help"></a>
## 7　疑難排解

| 現象 | 先看這裡 |
| --- | --- |
| 來源或 patch 指紋不符 | 核對 `PIN`、LF 換行、上游 Intel 轉換步驟與本機修改。保留原指紋 |
| 找不到編譯規則、連結規則或 oneMKL | 核對 Ninja 單配置 Release、`icpx`、`MKLROOT`、`maya-ds4` 和 `libmaya-onemkl.so`。以該版本重新建立獨立目錄 |
| 無法建立 Python 環境 | 先確認系統 Python 附有對應版本的 `venv` 與 pip，再執行步驟 4 |
| 缺張量或形狀錯誤 | 核對 1214、IQ3 檔名、DSpark 配對與 A/B 佈局，勿混用其他量化的主體 |
| 模型就緒但請求無正文 | 檢查模型 ID、`reasoning_content`、結束原因和等待時間。第一個串流片段可能是思考 |
| 記憶體不足或程序退出 | 停止該輪。`--ssd-cache 156` 佔用的是主記憶體專家快取額度，每卡另預留 2,304 MiB。清點其他工作和驅動佔用 |
| 裝置遺失、引擎重設或逐位檢查失敗 | 保留結束狀態及去識別的計數。先排除環境和同版重跑差異。不要把異常一輪計為成功 |

**重現範圍**　已從固定上游重建三組來源並核對摘要。第五版來源與既有實機測量使用的修改檔一致。已核對公開模型清單、測試客戶端和計時公式。這次未在一部全新的 Linux 雙 B60 主機上由公開流程完整編譯並重跑成績。其他硬體、驅動、編譯器及長期穩定性仍待獨立驗證。

[開始複測](benchmarks/README.md)　·　[閱讀引擎設計](docs/ENGINE.md)
