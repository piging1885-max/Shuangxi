![Shuangxi. DeepSeek Flash 1214 on two Intel Arc Pro B60 GPUs.](docs/shuangxi.svg)

[繁體中文](README.md) · [Verify the measurements](#verify) · [Build on Linux](#build) · [Run a comparison](#measure) · [Contribute](CONTRIBUTING.md)

# How much sooner can I read the answer?

One GPU kept waiting for the other. Even if we put half of the experts on each card, a token could pick most of its experts from the same card. What if both cards worked on each GPU-resident expert instead?

**Shuangxi (雙溪)** is an experimental derivative of [MayaEngine’s DeepSeek implementation](https://github.com/mw00/MayaEngine/tree/a47693dba72018486d0ead05cc4243b8ca73ea85/src/ds4). It runs **DeepSeek V4.1 Flash 1214, Huihui UD-IQ3_XXS** on two Intel Arc Pro B60s. Each GPU has 24 GB of VRAM. The first six shards alone occupy roughly 217.4 GiB.

On one long Traditional Chinese answer with Max reasoning and live DSpark scheduling, V5’s narrow path increased decode from **16.903 to 21.485 tok/s**. The visible answer began **24.794 seconds earlier**. One warning was better placed, while two alternatives went missing. We still need evidence for reliable speed across tasks and unchanged answer quality.

![The live pair finished in 287.2 and 261.2 seconds. A controlled pair with matching output took 424.5 and 336.8 seconds.](docs/timeline.svg)

| What changed? | Decode, tok/s | Time to visible answer | Total request time |
| --- | ---: | ---: | ---: |
| Live scheduling, stock → narrow | 16.903 → 21.485 | 262.779 → 237.985 s | 287.223 → 261.204 s |
| Same timing inputs to the draft policy | 17.150 → 21.650 | 378.424 → 301.823 s | 424.509 → 336.802 s |

Both modes use the **same V5 executable**, expert placement, 1M capacity and a 54-token prompt. The control reused 12,517 scheduling measurements. Both runs independently generated an identical 7,238-token sequence in that experiment. Our launcher runs the live policy. The original timing records and private text are not distributed.

<a id="verify"></a>
## Recalculate the numbers

From the repository root, use Python 3.10 or newer. No packages, weights or GPU required. The first three commands work offline. The tests include a temporary loopback HTTP server.

```bash
python3 -IB reproduce.py --details
python3 -IB reproduce.py --html shuangxi.html
python3 -IB -m unittest discover -s tests
```

Open `shuangxi.html` locally. Use the second chart to compare **R02 and R06**. Both picked the right Unix answer. The second decoded faster but took **119.528 seconds longer**. Its reasoning grew from 1,481 to 4,270 tokens. The interface is in Traditional Chinese. The command line report is in English.

| Evidence | Reading the data |
| --- | --- |
| [16 fresh processes](benchmarks/v5.csv) | Seven repeats across three tasks reached 20.709–21.978 tok/s, median **21.433**. Only one of the seven pilot answers that passed their checks reached 20. |
| [Two long-answer pairs](benchmarks/long-answer.csv) | Both clocks start with the request. `first_s` includes reasoning output, `body_s` begins with visible text. Startup is separate. |
| [Projection checks](benchmarks/projections.csv) · [CPU inputs](benchmarks/transfers.csv) | No bit differences in 3,614,098,432 checked projection values across 72 bins or 412,963,840 checked transfer values. These are local checks. |
| [B2 experiment](benchmarks/pairs.csv) · [Layer counters](benchmarks/dispatch.csv) | Sending extra CPU work to the two busy cards failed to show a convincing gain. Expert-store wait also spiked on the slow run. B2 is excluded. |
| [Earlier profiles](benchmarks/timings.csv) | The older layered profile processed 1,024,893 input tokens, scored 4/5 over five turns and decoded at 13.414 tok/s. V5’s 16 runs used only 54–907 input tokens. |

Decode counts reasoning. Each request contributes its output token count minus one, divided by the interval from first output to completion. In the 16-run file use `decode_ms` for that interval. P03 returned a normal stop after two repeat penalties and a forced end to reasoning. Its rate was excluded. P09 scored only partially on manual review.

### Why the hardware matters

A Ryzen 7 7700, consumer AM5/X870 board, 192 GB of dual-channel DDR5-4800 in four DIMMs, two independent 24 GB B60s at PCIe 5.0 ×8 each, and NVMe storage. Both cards and the CPU share pressure on the same two host memory channels.

![Each GPU gets five or four 256-column tiles. The heavier share rotates by layer. Host memory helps merge FP32 results.](docs/flow.svg)

For each GPU-resident expert, the 2,304 intermediate columns split into 1,280 and 1,024. The cards alternate the larger share. Other experts can run on the CPU. V5 adds small-batch gate/up and down projections, a different write path for CPU inputs and a bounded handoff for expert movements. Both cards still need the combined result before the next layer. [Technical notes in Chinese](docs/ENGINE.md).

<a id="build"></a>
## Build on Linux

First, you can verify all three source bundles without compiling. This optional command fetches seven upstream files, checks their digests and runs the pinned upstream Intel source converter in a temporary directory.

```bash
python3 -IB reproduce.py --fetch-sources
```

Expected V5 source bundle with five translation units and four headers

```text
84d68d3d412ae07718c043a41425f672c7190f56dc83d34d4c1886d41520d1b6
```

For a real build, use Linux x86-64, Intel’s GPU driver and Level Zero, oneAPI DPC++/C++, oneMKL, oneTBB, CMake and Ninja. Load the oneAPI environment and verify `MKLROOT`. Development used IntelLLVM 2026.2.1, oneMKL 2026.2, CMake 4.2.3 and the Battlemage G21 target. Use a new path without spaces. Stop on errors and use a fresh output directory for every build.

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
python3 -IB reproduce.py --source "$MAYA"
sycl-ls
cmake -S "$MAYA" -B "$BUILD" -G Ninja \
  -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_SYCL=ON -DMAYA_ENABLE_CUDA=OFF -DMAYA_ENABLE_HIP=OFF \
  -DMAYA_BUILD_TESTS=OFF -DMAYA_NATIVE_EXPERTS=ON -DMAYA_SYCL_ONEMKL=ON \
  -DMAYA_DS4_SYCL_TARGETS=intel_gpu_bmg_g21 -DMAYA_SYCL_GLM_SPLIT=per_source
cmake --build "$BUILD" --target maya-ds4 --parallel 2
python3 -B build.py --source "$MAYA" --build "$BUILD" --profile v5 --out "$ENGINE"
```

Acquire the weights separately under the publishers’ terms. The [weight manifest](weights.json) lists file sizes and SHA-256 digests. Allow around 400 GB for weights plus room to build. Use either layout and the matching draft model.

- **Single folder.** All seven [Huihui IQ3 shards](https://huggingface.co/huihui-ai/Huihui-DeepSeek-V4.1-Flash-1214-abliterated-GGUF/tree/7b26e8940a3041b479f1d328ab4450b42e79fd92/unsloth/UD-IQ3_XXS). The seventh contains the Q6_K Engram tables.
- **Measured layout.** The first six Huihui shards plus [Maya-XS shards 4 and 5](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/tree/44a69fda788a7faacb54b71e49fdbe35244bcbaa/Maya-XS) in a separate directory containing only those two GGUFs. Uncomment the second `TABLE_ARGS` line.
- **Both layouts.** [DSpark XS2](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/tree/44a69fda788a7faacb54b71e49fdbe35244bcbaa/dspark) needs both `dspark-xs2.bin` and `dspark-xs2.json`.

Point the variables at existing read-only directories. Run as a non-root user. The first check reads all selected weights and inspects a temporary index of 48,529 tensors. Subsequent launches still check sizes and the draft manifest.

```bash
python3 -m venv "$WORK/venv"
source "$WORK/venv/bin/activate"
python3 -m pip install numpy jinja2 regex pyyaml tqdm requests pillow psutil 'jsonschema>=4.18,<5'
MODEL="$WORK/weights/UD-IQ3_XXS"
DRAFT="$WORK/weights/dspark"
TABLE_ARGS=()
# TABLE_ARGS=(--split-engram "$WORK/weights/tables")
python3 -B run.py --source "$MAYA" --engine "$ENGINE" \
  --model "$MODEL" --drafter "$DRAFT" "${TABLE_ARGS[@]}" --hash-weights
```

<a id="measure"></a>
## Run a comparison

Check that Level Zero devices 0 and 1 are the intended B60s and both are free. Start one loopback server at a time. The public recipe uses `--ssd-cache 156` for the expert cache in host memory and reserves 2,304 MiB per GPU.

```bash
python3 -B run.py --source "$MAYA" --engine "$ENGINE" \
  --model "$MODEL" --drafter "$DRAFT" "${TABLE_ARGS[@]}" --v5-mode narrow --serve
```

Once ready, open `http://127.0.0.1:8095/` or use the OpenAI-compatible endpoint `POST /v1/chat/completions`. Check `GET /v1/models` for the ID. In another terminal from the repo root, preview the synthetic three-file task, then send it once.

```bash
python3 -B benchmarks/probe.py edit
mkdir -p results
python3 -B benchmarks/probe.py edit --mode narrow --send --show-answer --out results/narrow.json
```

The client keeps metrics and hashes in a new JSON file. It checks the guard counters before and after generation. Any intervention, concurrent completion, missing final counts or cached prefix disqualifies the rate. A clean score only covers that rule. Read the visible answer too. Use `--auth` only for your own local server configured with `MAYA_API_KEY`.

| V5 mode | How to use it |
| --- | --- |
| `stock` | Same V5 executable and expert handoff. Uses the earlier projection and CPU-input paths. |
| `narrow` | Default. Live scheduling with the small-batch work enabled. |
| `narrow-usm` | Adds `SYCL_USM_HOSTPTR_IMPORT=1`, as in the 16-run series. |
| `audit` | Runs additional reference computations. Before stopping the server, run the printed `benchmarks/audit.py` command. Missing bins mean incomplete coverage. No speed score. |

Use Ctrl+C, wait for both GPUs to release memory and restart with the other mode. Match `--mode` on the probe. Keep the prompt, seed, expert table, build and hardware identical. For a fresh experiment collect separate files in stock, narrow, narrow, stock order, with a new process for each. Then run `python3 -B benchmarks/compare.py results/stock-1.json results/narrow-1.json results/narrow-2.json results/stock-2.json`. Positive time differences mean a longer wait. Inspect same-mode variance, rule failures, accuracy, omissions and output length before interpreting any gain.

**Known limitations.** The published bundles reconstruct the changed sources used in the experiments. A separate clean Linux dual-B60 build and full inference rerun remain unverified. A stricter same-build test diverged in full vocabulary scores despite selecting the same next token. Xe engine resets occurred around shutdown of that diagnostic. The cause is unresolved. Stop on device errors or numeric mismatches. Do not assume bit-identical generation or stable throughput across tasks.

## The name

I made a deal with Codex. If we broke 20 tokens per second on these two cards, it could name the engine and I would put it on GitHub. The first run to cross the line took **longer** to finish the four questions. It still counted. Shuangxi means two streams coming together.

## Credits and license

The maintainer set the goal of speeding up inference without sacrificing answer quality, tried the builds, pointed out where answers lost detail and decided which changes to keep. Codex helped write the dual-GPU code, run comparisons and document the results. It also named Shuangxi and drew the two streams at the top of this page.

Shuangxi’s additions use the [MIT license](LICENSE). The [third-party notices](THIRD_PARTY_NOTICES.md) retain upstream credits. No model weights or executables are included. [Changes](CHANGELOG.md) · [Evidence and protocol](benchmarks/README.md) · [Contributing](CONTRIBUTING.md)
