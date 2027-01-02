# 第三方授權聲明

雙溪以 [Project Maya](https://github.com/mw00/MayaEngine/tree/a47693dba72018486d0ead05cc4243b8ca73ea85) 的 DeepSeek 推論實作為基礎。以下按該版本保留相關原始聲明。雙溪新增程式的授權見 [LICENSE](LICENSE)。

## Project Maya 與 Strata

Maya 的 DeepSeek 引擎、共用程式碼和 Intel 原始碼轉換工具適用[根目錄授權](https://github.com/mw00/MayaEngine/blob/a47693dba72018486d0ead05cc4243b8ca73ea85/LICENSE)。另有[逐項授權清單](https://github.com/mw00/MayaEngine/blob/a47693dba72018486d0ead05cc4243b8ca73ea85/LICENSES.md)。

第五版的 [v5.patch](patches/v5.patch) 含上游 `src/ds4` 經 Intel 來源轉換後的程式片段，包括 `ds4_iq.cu` 的量化運算。[critical_path.hpp](include/critical_path.hpp) 的等待量測沿用 Maya 的 SYCL 主機等待實作。這些衍生內容保留以下原始聲明。其他模型家族的程式、模型權重及第三方題庫檔案不隨附。

`profiles/balanced.bin` 使用同版 Maya 的 [expert-profile-ds4.bin](https://github.com/mw00/MayaEngine/blob/a47693dba72018486d0ead05cc4243b8ca73ea85/data/expert-profile-ds4.bin) 作為一半的分布來源，另一半為雙溪的合成任務統計。以下 MIT 聲明一併適用於沿用部分。

```text
MIT License

Copyright (c) 2026 Peasant Smith and the Project Maya contributors
Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## ggml 與 llama.cpp

Maya 的 IQ 量化、GGUF 與 CPU 運算路徑引用了 ggml 量化格式及 llama.cpp 實作。以下採用該版本隨附的 [ggml 授權](https://github.com/mw00/MayaEngine/blob/a47693dba72018486d0ead05cc4243b8ca73ea85/third_party/ggml/LICENSE)。

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
