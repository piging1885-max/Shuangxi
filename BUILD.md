# 雙溪的建置與執行

雙溪是給雙 Intel Arc Pro B60 的 DeepSeek 1214 文字推論實驗。公開版包含兩條修改路徑，沿用 [Project Maya](https://github.com/mw00/project-maya/tree/a47693dba72018486d0ead05cc4243b8ca73ea85) 的載入器、取樣器、DSpark 驗證與伺服器。建置時需要上游原始碼，跑推論時才需要模型。倉庫裡沒有執行檔、模型權重或聊天資料。

| 目標 | 從哪裡開始 | 會做什麼 |
| --- | --- | --- |
| 核對公開數字 | 第 1 步 | 讀取 15 筆逐題計時資料 |
| 檢視修改 | 第 2 步 | 在記憶體裡重建兩套原始碼，逐階段核對 SHA-256 |
| 編譯 | 第 3 步 | 從本機可信任的 Maya Ninja 建置目錄取得編譯參數 |
| 檢查權重 | 第 4、5 步 | 建立暫存索引並執行 `--pack-info` |
| 本機對話 | 第 6 步 | 載入一個模型，用 Maya 網頁或相容 API 送出請求 |

## 1. 先用 Python 重算成績

在雙溪倉庫根目錄執行。這一步只用 Python 3.10 以上的標準函式庫。

```bash
python3 -B tests/test_release.py
python3 -B benchmarks/report.py
```

[逐題數據](benchmarks/timings.csv) 中的 `first_s` 從送出請求算到第一個串流 token，`body_s` 是繁中長答開始顯示正文的時間。`wall_s` 包含等待和生成。`reused_tokens` 表示這次輸入有幾個 token 已算過。`check` 的 `ungraded` 代表沒有逐項核對答案。

生成速度用 `Σ(輸出 token − 1) ÷ Σ(wall_s − first_s)` 計算，含思考。連同讀題計算時用 `Σ輸出 token ÷ Σwall_s`。模型已經載入，啟動時間不計。兩組 32K 各四題都依次測查找、反序、十筆抽查和跨午夜計算。1M 多一題跨段彙總。表中的 1M 數據採用五題都完成的那輪，保留第三題未通過的結果。兩筆繁中長答的溫度是 1，種子都是 19174。這份資料可重算時間，無法用來重播原對話或獨立評分。

## 2. 準備固定的 Maya 版本

以下指令使用 Linux x86-64 和 Bash。從雙溪倉庫根目錄開始，在同一個 shell 依序操作。工作目錄建在倉庫旁邊，請選一個尚未使用、不含空白的路徑。先準備 Git、Python 3.10 以上和一個乾淨的 Python 環境。取得上游時只需執行一次。

```bash
SX="$PWD"
WORK="$(dirname "$SX")/shuangxi-work"
MAYA="$WORK/maya"
BUILD="$WORK/build"
PIN=a47693dba72018486d0ead05cc4243b8ca73ea85
mkdir -m 700 "$WORK"
git clone --filter=blob:none --no-checkout https://github.com/mw00/project-maya.git "$MAYA"
git -C "$MAYA" checkout --detach "$PIN"
git -C "$MAYA" rev-parse HEAD
```

先確認最後一行和 `PIN` 一致。只想檢查原始碼時，以下步驟不需要 Intel 工具鏈、顯示卡或模型。它會呼叫上游的 Intel 轉換工具，在獨立目錄重現 CMake 產生的三個 SYCL 輸入。任一指令報錯時先處理錯誤，再進行下一步。

```bash
python3 -B "$MAYA/tools/intel_src_pass.py" --root "$MAYA" --out "$WORK/check/intel_src" \
  src/ds4/ds4_model.cu src/ds4/ds4_kernels.cu src/ds4/ds4_gguf.cu
for variant in parallel layered
do
  python3 -B "$SX/build.py" --source "$MAYA" --build "$WORK/check" --profile "$variant" --verify
done
```

`--verify` 會核對上游的 CMake 入口、Intel 轉換工具、四個編譯單元及三個標頭。要閱讀重建結果，可將 `--verify` 改成 `--prepare --out "$WORK/view-$variant"`。請保留 LF 換行。每次建置雙溪都使用新目錄，工具會拒絕覆寫之前的輸出。

[共同修改](patches/common.patch) 套在 Intel 轉換後的三個 GPU 檔和上游原始的 CPU 檔。之後只套[同層](patches/parallel.patch)或[分層](patches/layered.patch)其中一份。請勿把兩者串接，或直接在上游 CUDA 原始碼執行 `git apply`。[sources.json](sources.json) 列出各階段的預期內容摘要。`include/ws_ds41_lora.hpp` 是建置時包含的可選支援程式，這裡的 IQ3 設定沒有載入轉接權重。

## 3. 在 Linux 編譯

先準備 Linux 環境，裝好 Intel GPU 驅動、Level Zero、Intel oneAPI DPC++/C++、oneMKL 與 oneTBB。先依安裝方式載入 oneAPI 的環境變數。確認 `icpx`、`sycl-ls`、`cmake` 與 `ninja` 在搜尋路徑中，`MKLROOT` 指向可用的 oneMKL。開發機使用 IntelLLVM 2026.2.1、oneMKL 2026.2、CMake 4.2.3、Ninja 和 Release 模式。原始碼針對 Battlemage G21 預先編譯。其他裝置與編譯器版本尚未驗證。

```bash
icpx --version
sycl-ls
cmake -S "$MAYA" -B "$BUILD" -G Ninja \
  -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_SYCL=ON -DMAYA_ENABLE_CUDA=OFF -DMAYA_ENABLE_HIP=OFF \
  -DMAYA_BUILD_TESTS=OFF -DMAYA_NATIVE_EXPERTS=ON -DMAYA_SYCL_ONEMKL=ON \
  -DMAYA_DS4_SYCL_TARGETS=intel_gpu_bmg_g21 -DMAYA_SYCL_GLM_SPLIT=per_source
cmake --build "$BUILD" --target maya-ds4 --parallel 2
```

檢查 CMake 是否找到 oneMKL，並確認 `$BUILD/libmaya-onemkl.so` 存在。只需要同層版可以只執行第一條建置命令。

```bash
python3 -B "$SX/build.py" --source "$MAYA" --build "$BUILD" \
  --profile parallel --out "$WORK/parallel"
python3 -B "$SX/build.py" --source "$MAYA" --build "$BUILD" \
  --profile layered --out "$WORK/layered"
```

`build.py` 使用 `ninja -t commands maya-ds4` 擷取同一建置的編譯與連結規則。它重編四個檔案，讓修改過的 CPU 物件先於原本的靜態程式庫連結，並將 oneMKL 介面庫複製到新執行檔旁。保留輸出目錄內的 `shuangxi-ds4`、`libmaya-onemkl.so` 和 `shuangxi.profile`。如只想檢查編譯語法，在建置命令加上 `--syntax` 並改用另一個新輸出目錄。

## 4. 選擇一套模型檔

依發布者的使用條款取得下列檔案。所有檔名、檔案大小和公開版本的 SHA-256 都列在 [weights.json](weights.json)。下列兩種方式擇一即可，兩者都要另備 DSpark。

- **建議先用七片原版**。從 [Huihui UD-IQ3_XXS](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-abliterated-GGUF/tree/7b26e8940a3041b479f1d328ab4450b42e79fd92/unsloth/UD-IQ3_XXS) 取得編號 1 至 7 的 GGUF，放在同一目錄。第 1 片有詞表及描述資料，第 2 至 6 片是主體張量，第 7 片存放 Q6_K Engram。七片合計約 367.6 GiB。
- **已有 Maya-XS 分片時**。保留上述第 1 至 6 片，另將 [Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/tree/44a69fda788a7faacb54b71e49fdbe35244bcbaa/Maya-XS) 的第 4、5 片放在一個只含這兩個 GGUF 的目錄，用 `--split-engram` 指向該目錄。這是實測的讀取方式。主體仍是 Huihui IQ3。
- **DSpark**。從[同版草稿模型](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/tree/44a69fda788a7faacb54b71e49fdbe35244bcbaa/dspark) 取得 `dspark-xs2.json` 與 `dspark-xs2.bin`，放在一起。兩者合計約 4.25 GB。

請把權重放在可信任的唯讀位置。用來建立索引的空間很小，無須再複製整套權重。上游索引格式對路徑有部分限制，建議各目錄名都不要包含空白。

## 5. 只檢查索引

把 `MODEL` 和 `DRAFT` 改為你實際的目錄，`ENGINE` 選擇第 3 步建好的其中一個目錄。一般帳號執行即可。使用七片原版時，保持 `TABLE_ARGS=()`。若你已經有兩片獨立的 Engram，請改成 `TABLE_ARGS=(--split-engram "$WORK/tables")`，並按實際情況調整路徑。

```bash
MODEL="$WORK/weights/UD-IQ3_XXS"
DRAFT="$WORK/weights/dspark"
ENGINE="$WORK/parallel"
TABLE_ARGS=()
python3 -B "$SX/run.py" --source "$MAYA" --engine "$ENGINE" \
  --model "$MODEL" --drafter "$DRAFT" "${TABLE_ARGS[@]}"
```

工具會核對檔名、檔案大小及草稿清單摘要。加上 `--hash-weights` 才會逐一讀完並檢查所有選用的權重，第一次使用時建議加上。兩種檔案布局都應有 48,529 筆張量索引，包含 DSpark 和兩張 Q6_K 表。工具只在本次的暫存索引移除第 8 至 28 層兩種 Q8_0 矩陣多出的單位維度，共 42 筆。原檔位移、位元組數及權重保持不變。

預設會執行引擎的 `--pack-info`，核對檔案可讀性和量化格式支援，接著結束。若檢查失敗，先看第一個錯誤，確認上游版本、分片和目錄。通過靜態檢查後，顯存容量、生成品質及速度都還需要實測。

### 選擇專家頻次檔

`parallel` 和 `layered` 都支援以下選項，檢查與啟動時使用同一個選項即可。更換頻次檔只需重新啟動，也能沿用原本的編譯結果。

| 啟動參數 | 初始配置 |
| --- | --- |
| 省略或 `--expert-preset balanced` | 雙溪實測的 [Shuangxi Balanced](profiles/README.md) |
| `--expert-preset maya` | 固定版 Maya 的 `data/expert-profile-ds4.bin`，與首版公開設定一致 |
| `--expert-profile /path/to/counts.bin` | 自訂的 40 × 384 個小端序 uint32 計數 |

兩個內建選項會驗證 SHA-256。使用自訂檔時只檢查檔案長度，請自行確認來源。選項互斥，缺檔或驗證失敗會中止。請在啟動訊息中核對 `Engine` 和 `Expert placement`。所有選項都使用 `--profile-readonly`，不會把新對話的統計寫回檔案。

## 6. 在本機對話

先確認兩張卡都空閒，並在 Level Zero 列為第 0、1 張裝置。這兩種設定各自都會使用兩張卡。讀題區塊設為 16,384，每張卡預留 2,304 MiB。`--ssd-cache 156` 是 Maya 放在主記憶體裡的專家快取額度。請在有足夠餘量的 192 GB 級機器上使用，保留系統與應用程式所需資源。

以下在目前 Python 虛擬環境安裝[上游列出的執行依賴](https://github.com/mw00/project-maya/blob/a47693dba72018486d0ead05cc4243b8ca73ea85/setup.py)。已安裝的環境可以跳過第一行。

```bash
python3 -m pip install numpy jinja2 regex pyyaml tqdm requests pillow psutil 'jsonschema>=4.18,<5'
python3 -B "$SX/run.py" --source "$MAYA" --engine "$ENGINE" \
  --model "$MODEL" --drafter "$DRAFT" "${TABLE_ARGS[@]}" --serve
```

等候 Maya 顯示就緒，再從同一台電腦開啟 `http://127.0.0.1:8095/`。這是公開工具的本機回環位址與上游預設連接埠。也可在另一個終端機向本機 API 送出測試。以下範例適用同層版，若使用分層版請改成 `deepseek-1214-shuangxi-layered`。實際模型名稱可查 `/v1/models`。

```bash
curl -fsS http://127.0.0.1:8095/v1/models
curl -fsS -N http://127.0.0.1:8095/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-1214-shuangxi-parallel","messages":[{"role":"user","content":"請用繁體中文解釋記憶體容量和頻寬有何不同。"}],"reasoning_effort":"max","temperature":0,"max_tokens":2048,"stream":true}'
```

按 Ctrl+C 結束，等引擎退出並釋放顯存再換另一套。`--port` 可指定其他本機連接埠。看見新程序啟動時請等到就緒並確認回覆。第一次讀取長文可能需要很久。

### 重現範圍

- 原始碼已和開發機上兩組實測所用的編譯單元核對，包含四份來源和相應標頭。已從實際 Ninja 規則解析編譯計畫。公開建置工具沒有在乾淨 Linux 環境完整重編並重跑全部推論。
- 七片和分開儲存的 Engram 已用公開檔頭及 DSpark 清單比對索引，名稱、形狀、型別和大小相符。這項檢查沒有重讀所有權重內容。實機成績採用分開儲存的 Engram。
- 雙溪實測使用的專家頻次檔已隨附。使用其他配置時，請一併註明引擎版本、頻次檔、輸入、思考設定、輸出上限與停止原因，分開比較讀題時間、生成速度和答案完整度。
- 雙溪使用上游的文字介面。`parallel` 讓兩張卡一起算一個專家，透過主記憶體以 FP32 合併。`layered` 將 40 層分成 10 層和 30 層。順序與浮點數捨入可能改變後續輸出，同一個種子也可能生成不同長度的答案。
