# Ling-3.3-flash (EXL3 2.5 bpw (`mul1`) + Official DSpark, 1M Context + Vision) on 1x Apple M5 Ultra (512 GB)

**[Live Telemetry Dossier (Dense4 `20261230-133516-logic`)](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dense4bpw-dspark-m5-ultra-512/20261230-133516-logic/)** | **[Live Telemetry Dossier (FP8 Backbone `20261226-063631-logic`)](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/20261226-063631-logic/)** | **[HF Dense4 Weights (`171.26 GiB`)](https://huggingface.co/BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-dense4bpw)** | **[HF FP8-Backbone Weights (`178.12 GiB`)](https://huggingface.co/BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-mul1)** | **[Official Lossless Baseline](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/)**

Run the **550B-parameter (`inclusionAI/Ling-3.3-flash`, hybrid KDA + MLA + BailingCSAIndexer + 512-expert MoE + Qwen3-MoE-ViT vision)** model paired with the official **BF16 DSpark drafter** (`inclusionAI/Ling-3.3-flash-dspark`, 3-layer MLA SWA-2048 + 128E top-4 MoE + rank-256 Markov head, `block_size=5`) on a single **Apple M5 Ultra (512 GB unified)** at native **1M context (`1,048,576` tokens)** using **TensorFold native Metal 4 NAX** ([PR #12052](https://github.com/ashhart/TensorFold/pull/12052), stacked on [PR #11922](https://github.com/ashhart/TensorFold/pull/11922)).

## At a Glance (`20261226-063631-logic` on 1x Apple M5 Ultra 512 GB)

| Metric | Verified Result | Details |
|---|---:|---|
| **Checkpoint & Pinned Weight SHA** | **`178.12 GiB`** | [`BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-mul1`](https://huggingface.co/BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-mul1) @ `9df8bfde36be` (`178.08 GiB` weights, universal FP8 backbone) |
| **Official Drafter** | **BF16 DSpark** | [`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark) (clean weights `5f452e1905d3`, config `209b980dcb8f`, `block_size=5`, `block=4.17ms, target(1=62.00ms, 6=68.24ms)`) |
| **Engine PR & Commit** | **PR `#12052` (`38c2f49a2a`)** | [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold) `pr/ling33-metal-quant` (measured run commit `7ce16ac88c`) |
| **Context / Cold Load** | **`1,048,576` tok / `26.1s`** | Single M5 Ultra 512 GB, `TF_LING_BACKBONE=bf16`, `1.77 GiB` Qwen3-MoE-ViT vision tower, warm prefix cache enabled |
| **Speculative Decode** | **`47.0 tok/s` (`3.09x`)** | vs `15.2 tok/s` plain (`53.4` code, `55.6` structured), **`4/4` EXACT** greedy parity, `3.39 tok/rnd`, `48%` accept, `72.1 ms/rnd` |
| **Cold Prefill (`4.1K / 16.4K / 32.8K`)** | **`997.6 / 1,014.6 / 975.2 tok/s (4.1K / 16.4K / 32.8K)`** | 4,142 tok: 997.6 tok/s (4.15s); 16,428 tok: 1,014.6 tok/s (16.19s); 32,813 tok: 975.2 tok/s (33.65s) |
| **Logic Gate (Thinking Off / On)** | **`9/10 (90.0%) @ 47.9 tok/s` / `10/10 (100.0%) @ 44.3 tok/s (0 leaks)`** | Zero truncations, zero `<think>` leaks |
| **MMLU-57 / GSM8K-50 (Thinking Off)** | **`50/57 (87.7%) @ 41.6 tok/s` / `48/50 (96.0%) @ 52.8 tok/s`** | Official lossless FP8 + DSpark baseline: `51/57` MMLU, `50/50` GSM8K |
| **Built-in Vision (`Qwen3-MoE-ViT`)** | **`6/6 (100.0%) @ 33.0 tok/s (8.8s)`** | Native multimodal image inputs |
| **Structured / Tools / Agentic** | **`18/18` (`12/12` parity) / `5/5` / PASS** | Hermes multi-turn agentic: PASS (31.7s, 6 replies, 4/4 modules, 0 repeats, T1 905.3 tok/s, 88.4% warm cache, 3.42s avg TTFT) |

## Official Lossless vs 2.5 bpw Comparison

| Configuration | Hardware | Context | Spec Decode | Plain Decode | Prefill (4K / 16K / 32K) | Logic (Off / On) | MMLU | GSM8K | Vision | Struct / Tools |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| [Official FP8 + DSpark](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/) | 2x M5 Ultra 512 GB | 1M | 35.1 tok/s (`3.55x`) | 9.9 tok/s | 194 / 192 / 191 tok/s | 10/10 / 10/10 | 51/57 | 50/50 | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + 4 bpw Dense + DSpark](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dense4bpw-dspark-m5-ultra-512/20261230-133516-logic/) | 1x M5 Ultra 512 GB | 1M | **53.2 tok/s (`2.30x`)** | **23.1 tok/s** | **1,020 / 1,054 / 1,019 tok/s** | **10/10 / 10/10** | 50/57 | 49/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + 4 bpw Dense + DSpark](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dense4bpw-dspark-m5-ultra-512/20261230-135047-logic/) | 1x M5 Ultra 512 GB | 1M | 45.1 tok/s (`2.22x`) | 20.3 tok/s | 671 / 681 / 667 tok/s | **10/10 / 10/10** | 50/57 | **50/50** | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + FP8 Backbone + DSpark](https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-m5-ultra) | 1x M5 Ultra 512 GB | 1M | 47.0 tok/s (`3.09x`) | 15.2 tok/s | 998 / 1,015 / 975 tok/s | 9/10 / 10/10 | 50/57 | 48/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + FP8 Backbone + DSpark](https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-m5-ultra) | 1x M5 Ultra 512 GB | 1M | 48.6 tok/s (`3.47x`) | 14.0 tok/s | 740 / 743 / 722 tok/s | 10/10 / 10/10 | 50/57 | 49/50 | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + 4 bpw Dense + DSpark](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dense4bpw-dspark-2x-dgx-spark-roce/20261230-160927-logic/) | 2x DGX Spark 128 GB | 256K | 37.6 tok/s (`1.99x`) | 18.9 tok/s | 535 / 454 / 420 tok/s | 10/10 / 10/10 | 51/57 | 49/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + 4 bpw Dense + DSpark](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dense4bpw-dspark-2x-dgx-spark-roce/20261230-152246-logic/) | 2x DGX Spark 128 GB | 256K | 31.5 tok/s (`1.71x`) | 18.4 tok/s | 523 / 483 / 457 tok/s | 9/10 / 10/10 | 51/57 | 48/50 | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + FP8 Backbone + DSpark](https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-2x-dgx-sparks) | 2x DGX Spark 128 GB | 256K | 29.8 tok/s (`2.10x`) | 14.2 tok/s | 545 / 470 / 446 tok/s | 10/10 / 10/10 | 52/57 | 48/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + FP8 Backbone + DSpark](https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-2x-dgx-sparks) | 2x DGX Spark 128 GB | 256K | 35.8 tok/s (`2.27x`) | 15.8 tok/s | 599 / 481 / 386 tok/s | 10/10 / 10/10 | 50/57 | 50/50 | 6/6 | 18/18 / 5/5 |

## Dense 4.0 bpw Backbone Variant (`20261230-133516-logic`)

Quantizing the `621` dense/attention/shared linear projections to EXL3 4.0 bpw (`mul1`) while keeping router gates, `b_proj`, `kv_a`, `w_kc`/`w_vc`, BailingCSAIndexer, embeddings, `lm_head`, and Qwen3-MoE-ViT in lossless BF16 cuts disk footprint to `171.26 GiB` and raises 1x M5 Ultra plain decode from `15.2` to **`23.1 tok/s` (+52.0%)**, speculative decode from `47.0` to **`53.2 tok/s`** (`67.1` struct, `56.8` code, `47.4` list, `41.5` prose, `4/4` EXACT, `3.30 tok/rnd`, `64%` accept, `62.1 ms/rnd`), cold prefill to **`1,020.2 / 1,054.4 / 1,019.0 tok/s`** (4K/16K/32K), Hermes multi-turn agentic to **`29.9s`** (turn1 `937.7 tok/s`, `88.4%` warm cache, `3.16s` avg TTFT), logic gate to **`10/10` off (`54.7 tok/s`) / `10/10` on (`45.6 tok/s`, `0` leaks)**, MMLU `50/57`, GSM8K **`49/50 (98.0%)`**, vision **`6/6` (`30.5 tok/s`)**, structured `18/18` (`12/12` parity), and tools `5/5`.

- **Live Dossier & Logic Gate:** [`20261230-133516-logic`](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dense4bpw-dspark-m5-ultra-512/20261230-133516-logic/) | [10-Question Logic Gate](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dense4bpw-dspark-m5-ultra-512/)
- **Pinned Weights:** [`BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-dense4bpw`](https://huggingface.co/BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-dense4bpw) @ `d312456a8629be566fd4ba0fae84ca1387d8c9fe` (`171.26 GiB`)
- **Engine Branch:** [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/ling33-dense4-metal) `feat/ling33-dense4-metal` (HEAD `5a3a6d9488`, measured commit `3023014afb`)

```bash
hf download BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-dense4bpw \
  --revision d312456a8629be566fd4ba0fae84ca1387d8c9fe \
  --local-dir ~/models/Ling-3.3-flash-EXL3-2.5bpw-dense4bpw

git clone --branch feat/ling33-dense4-metal --single-branch \
  https://github.com/cantkow/TensorFold.git ~/github/TensorFold
cd ~/github/TensorFold && git checkout 5a3a6d9488 && zig build native -Doptimize=ReleaseFast

MODEL="$HOME/models/Ling-3.3-flash-EXL3-2.5bpw-dense4bpw" \
NAME="Ling-3.3-flash-EXL3-2.5bpw-dense4bpw" \
TENSORFOLD_API_KEY="apikey" ./serve_target.sh up 8888
```

## Quantization and Architecture Notes

Routed MoE experts (layers 4..71, 512 experts/layer, 546B routed weights) are quantized from the official lossless FP8 checkpoint (`inclusionAI/Ling-3.3-flash` @ `dc830a57e4d0`) to EXL3 2.5 bpw (`mul1` codebook, `K=2.5`). Dense layers 0..3, KDA/MLA/CSA attention projections, BailingCSAIndexer weights, and shared experts are stored verbatim in official FP8 E4M3 block-128; embeddings, `lm_head`, and the Qwen3-MoE-ViT vision tower remain lossless BF16. Setting `TF_LING_BACKBONE=bf16` on Metal natively dequantizes the official FP8 backbone tensors to exact BF16 at load, allowing this single 178.12 GiB universal checkpoint to run on both 1x Apple M5 Ultra 512 GB (Metal 4 NAX, 1M context) and 2x NVIDIA DGX Spark 128 GB (CUDA SM12.1).

## Quick Start

### 1. Download Pinned Weights (`178.12 GiB`) and Official DSpark Drafter

```bash
hf download BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-mul1 \
  --revision 9df8bfde36be90fb848caa194cc0f3ae4c53f1cf \
  --local-dir ~/models/Ling-3.3-flash-EXL3-2.5bpw-mul1

# Download official DSpark clean weights and config
hf download inclusionAI/Ling-3.3-flash-dspark \
  --revision 5f452e1905d30e78829b2fb0b3bdd9ad461c80db \
  --local-dir ~/models/Ling-3.3-flash-dspark
hf download inclusionAI/Ling-3.3-flash-dspark config.json \
  --revision 209b980dcb8f \
  --local-dir ~/models/Ling-3.3-flash-dspark
```

### 2. Build TensorFold Native Metal (`Zig 0.17.0` + Xcode Metal Toolchain)

```bash
git clone --branch pr/ling33-metal-quant --single-branch \
  https://github.com/cantkow/TensorFold.git ~/github/TensorFold
cd ~/github/TensorFold
git checkout 38c2f49a2a
zig build native -Doptimize=ReleaseFast
```

### 3. Launch on `0.0.0.0:8888`

```bash
git clone https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-m5-ultra.git
cd ling-33-flash-exl3-2p5bpw-m5-ultra
TENSORFOLD_API_KEY="apikey" ./serve_target.sh up 8888
TENSORFOLD_API_KEY="apikey" ./serve_target.sh status 8888
```

### 4. Query the Server (OpenAI-Compatible API)

```bash
curl -sS http://<mac-ip>:8888/v1/chat/completions \
  -H "Authorization: Bearer apikey" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Ling-3.3-flash-EXL3-2.5bpw",
    "messages": [{"role": "user", "content": "Explain how DSpark speculative decoding pairs with hybrid KDA+MLA MoE inference in 3 bullets."}],
    "max_tokens": 512
  }'
```

## Qualification Results (`recipe-harness`)

### 10-question logic gate (Thinking Off vs Thinking On)

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/) | [Run `20261226-063631-logic` Dossier](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/20261226-063631-logic/)

- **Thinking Off** (`max_tokens=16,384`): **9/10 (90.0%)** | **47.9 tok/s** | 9,638 completion tokens | 201.4s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **44.3 tok/s** | 13,691 completion tokens | 37,118 reasoning chars | 309.3s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 40.7 tok/s, 83.94s, 3,419 tok) | **PASS** (`3`, 36.4 tok/s, 54.45s, 1,983 tok, 7,593c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 53.1 tok/s, 9.85s, 523 tok) | **PASS** (`C`, 40.9 tok/s, 10.19s, 417 tok, 1,418c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 51.0 tok/s, 11.26s, 574 tok) | **PASS** (`Bob`, 52.5 tok/s, 27.50s, 1,443 tok, 3,122c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 52.5 tok/s, 14.90s, 782 tok) | **PASS** (`Delta`, 47.0 tok/s, 11.75s, 552 tok, 1,255c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 54.6 tok/s, 6.10s, 333 tok) | **PASS** (`25`, 46.3 tok/s, 8.03s, 372 tok, 599c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 60.0 tok/s, 7.08s, 425 tok) | **PASS** (`23`, 55.4 tok/s, 10.53s, 583 tok, 732c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 52.5 tok/s, 8.12s, 426 tok) | **PASS** (`68`, 55.2 tok/s, 17.16s, 947 tok, 1,588c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **FAIL** (`9`, 46.1 tok/s, 30.17s, 1,392 tok) | **PASS** (`21`, 41.7 tok/s, 138.50s, 5,772 tok, 17,870c think) | **+thinking fixed** | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 61.1 tok/s, 21.79s, 1,332 tok) | **PASS** (`58`, 52.7 tok/s, 20.24s, 1,066 tok, 1,485c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 52.7 tok/s, 8.21s, 432 tok) | **PASS** (`100`, 50.9 tok/s, 10.92s, 556 tok, 1,456c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/dedup-invariant/) |

### speculative decoding (drafted vs undrafted)

- **Speculative Decoding**: Drafted **47.0 tok/s** vs Undrafted **15.2 tok/s** (**3.09x** speedup) | Greedy parity **4/4** exact | Engine **3.39 tok/round**, 48% accepted

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 37.8 | 17.6 | **2.15x** | 0.51s | **EXACT** (`08992396e112`) |
| `code` | 53.4 | 15.7 | **3.40x** | 0.66s | **EXACT** (`5e0c28ca9147`) |
| `structured` | 55.6 | 14.0 | **3.97x** | 0.68s | **EXACT** (`42fed64fe9e4`) |
| `list` | 41.0 | 13.7 | **2.99x** | 0.68s | **EXACT** (`043cb9dcf466`) |

### built-in vision check

- **Built-in Vision Check**: **6/6 (100.0%)** | **33.0 tok/s** | 290 completion tokens | 8.8s total

| # | Case | Dimension | Expected | Result |
|---:|---|---|---|---|
| 1 | `color-shape` | Color and shape recognition | `red circle` | **PASS** (`red circle`, 25.2 tok/s, 1.19s, 30 tok) |
| 2 | `ocr-code` | Verbatim alphanumeric OCR | `CODE-4829` | **PASS** (`CODE-4829`, 27.8 tok/s, 0.94s, 26 tok) |
| 3 | `object-count` | Visual object counting | `5` | **PASS** (`5`, 16.9 tok/s, 0.89s, 15 tok) |
| 4 | `spatial-layout` | Spatial localization (left vs right) | `triangle` | **PASS** (`triangle`, 36.9 tok/s, 1.35s, 50 tok) |
| 5 | `multi-image-compare` | Multi-image OCR + arithmetic | `164` | **PASS** (`164`, 41.1 tok/s, 1.68s, 69 tok) |
| 6 | `chart-bar-max` | Chart / bar height comparison | `B` | **PASS** (`B`, 36.3 tok/s, 2.76s, 100 tok) |

### checks

| Check | Result |
|---|---|
| agentic-hermes | right; 6 replies, 4/4 trail modules read, 0 repeat reads, longest identical run 1, peak prompt 24025 tokens; turn1 13176 tok @ 905.3 tok/s (14.555s), warm cache 88.4% (avg ttft 3.42s), 31.7 s |
| gsm8k | gsm8k (thinking off): 48/50 (96.0%); 0 errors, 1 cut, 52.8 tok/s (244s) |
| mmlu | mmlu (thinking off): 50/57 (87.7%, 57 subj x 1); 0 errors, 2 cut, 41.6 tok/s (382s) |
| prefill | 4142 tokens 997.6 tok/s (4.152 s), 16428 tokens 1014.6 tok/s (16.192 s), 32813 tokens 975.2 tok/s (33.648 s) |
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |

## WebGL2 GPU Demos, Torchlight Depths & 3D Voxel Suites

All five core WebGL2 GPU shaders (`demo-suite`), the self-playing 3D isometric game (`torchlight-depths`), and all three 3D voxel scenes (`voxel`, `voxel-coral`, `voxel-demo94`) were measured in both Thinking Off (`direct`) and Thinking On (`thinking`) modes and published to [`recipes.c21r.com`](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/).

| Suite / Scene | Run | First-Shot Pass | Rendered | Notes & Live Link |
|---|---|---:|---:|---|
| `black-hole-lensing` | [`20261226-135711-demo-suite`](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/20261226-135711-demo-suite/) | **2/2** | **2/2** | 46.3 tok/s avg, `zfight=0px`, [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/black-hole-lensing.thinking.scene.html) |
| `fractal-golden-cathedral` | `20261226-135711-demo-suite` | **1/2** | **2/2** | Thinking PASS (39.6 tok/s), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/fractal-golden-cathedral.thinking.scene.html) |
| `gpu-curl-particles` | `20261226-135711-demo-suite` | 0/2 | **1/2** | Thinking rendered on repair 2/2 (57.7 tok/s), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/gpu-curl-particles.thinking.scene.html) |
| `chrome-glass-kinetics` | `20261226-135711-demo-suite` | **1/2** | **1/2** | Thinking PASS (38.0 tok/s), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/chrome-glass-kinetics.thinking.scene.html) |
| `navier-stokes-cymatics` | `20261226-135711-demo-suite` | **1/2** | **2/2** | Thinking PASS (39.8 tok/s), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/navier-stokes-cymatics.thinking.scene.html) |
| `torchlight-depths` | [`20261226-170254-torchlight-depths`](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/20261226-170254-torchlight-depths/) | 0/2 | **1/2** | Direct rendered (47.5 FPS, 81.2 tok/s avg), [Play Live](https://recipes.c21r.com/demos/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/torchlight-depths.direct.scene.html) |
| `terraced-aqueduct-glasshouse` | [`20261226-183243-voxel`](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/20261226-183243-voxel/) | 0/2 | **2/2** | 42.1 tok/s avg, [3D Scene](https://recipes.c21r.com/voxel/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/terraced-aqueduct-glasshouse.thinking.scene.html) |
| `sunken-coral-metro` | [`20261226-190229-voxel-coral`](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/20261226-190229-voxel-coral/) | 0/2 | **2/2** | Thinking `cop=0`, `dup=0`, `zfight=25px` (45.0 tok/s avg), [3D Scene](https://recipes.c21r.com/voxel/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/sunken-coral-metro.thinking.scene.html) |
| `second-voxelity-94` | [`20261226-214240-voxel-demo94`](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/20261226-214240-voxel-demo94/) | 0/2 | 0/2 | 43.0 tok/s avg (render errors in direct/thinking) |

## Related Links

- **Live Target Dossier (Dense4):** https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dense4bpw-dspark-m5-ultra-512/
- **Live Target Dossier (FP8 Backbone):** https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-m5-ultra-512/
- **Ling-3.3-flash Family Hub & Live Demos:** https://recipes.c21r.com/models/ling-3-3-flash/ | [WebGL2 Demos](https://recipes.c21r.com/modalities/demos/) | [3D Voxels](https://recipes.c21r.com/modalities/voxel/) | [3D Games](https://recipes.c21r.com/modalities/games/)
- **Dense4 Weights (Hugging Face):** https://huggingface.co/BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-dense4bpw
- **Universal FP8-Backbone Weights (Hugging Face):** https://huggingface.co/BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-mul1
- **2x NVIDIA DGX Spark Recipe:** https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-2x-dgx-sparks
- **1x M5 Ultra FITQ 2.0 2.5 bpw (`fq2p5`) Recipe:** https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-m5-ultra
- **Official Lossless FP8 Reports:** [Plain](https://recipes.c21r.com/target/ling-33-flash-fp8-2x-m5-ultra-rdma/) | [With DSpark](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/)
