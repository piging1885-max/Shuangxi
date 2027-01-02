[雙溪 Shuangxi](README.md)　·　[English](README.en.md)　·　[測試說明](benchmarks/README.md)

# 複測、提案與回報 · Contributing

最有用的回報，是另一個人能在自己的電腦上把同一個差異做出來。慢了、當機了、答錯了、只在第二次執行才出現問題，都值得留下。

A result is useful when another person can reproduce it. Include slow runs, failed checks and missing answers. A shorter answer can make a slower engine appear faster.

## 我想先跑一次 · First run

```bash
git rev-parse HEAD
python3 -IB reproduce.py --details
python3 -IB -m unittest discover -s tests
```

有雙 B60 時再看[建置指南](BUILD.md)和[逐題量測](benchmarks/README.md#collect)。先從合成題開始，使用新引擎程序與預設防重複規則。若要提交數字，請先逐欄檢查。不要貼上終端機全文。

For GPU work, follow the [English build and test steps](README.en.md#build). Use synthetic prompts, one idle server and one fresh process per measured response. Look at each field before sharing.

## 可直接使用的回報格式 · Report template

```text
Shuangxi commit / upstream commit
Compiler / oneMKL / driver versions
GPU family and number / PCIe generation and width / RAM capacity and channels
Build profile / V5 mode / expert preset / weight layout / full hashes checked?
Task ID / effort / temperature / seed / output limit / order of runs
Input tokens / reused tokens / reasoning units (tokens or chars) / total tokens
Startup / first output / first visible body / completion (seconds)
Decode tok/s and formula / stop reason / guard events / flags / rule result
Same-build variation / number of completed and aborted attempts
What improved? What took longer? Which details were wrong or missing?
Minimal steps for reproducing the problem
```

- **只需要一般規格和公開版本。** 請排除姓名、帳號、機器名稱、序號、網路位址、權杖、金鑰、內部目錄、私人輸入和生成原文。避免上傳日誌、完整環境變數、權重、裝置傾印或私人資料的雜湊。
- **Use generic hardware specs and public revision IDs.** Leave out personal identifiers, internal paths, addresses, credentials, private text and its hashes. Do not attach raw logs, environment dumps, weights, device dumps or screenshots containing them.
- **保留反例。** 若同版已出現重設或數值分歧，請先回報差異發生在哪一步。若結果只是首次觀察，請標成單次結果。
- **Keep negative evidence.** If an engine reset or numerical mismatch occurs, stop and describe the first failing step. Distinguish isolated observations from repeated measurements.

## 修改程式 · Changes

1. 先說清楚改哪裡、預期省哪段時間、哪組對照能推翻假設。Describe the changed path, the time it should save and what would disprove the hypothesis.
2. 保留舊路徑及診斷。只改一個可解釋的因素。修改思考量、取樣、上下文或停止規則時，另列實驗。Keep the previous path and diagnostics available. Test generation-policy changes separately from kernel changes.
3. 檢查程式、文件與資料。Use `python3 -IB reproduce.py --source /path/to/pinned-maya` to rebuild the transformed source bundles. If a file intentionally changed, review the diff, regenerate the checksum manifest from the intended tracked files, then inspect that diff too. Refreshing checksums never substitutes for explaining a changed source fingerprint.
4. 變更授權相關檔案時保留上游聲明。Retain [upstream notices](THIRD_PARTY_NOTICES.md) and include tests for both successful and rejected inputs. Identify which steps used hardware.

若你發現憑證或其他敏感內容，請勿在公開討論貼出。Please do not put credentials or sensitive data in public reports.
