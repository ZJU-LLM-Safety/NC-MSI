# NC-MSI 优化版复现指南

代码包包含 NC-MSI-PG/JD 归因、SET、SPA、SafeAdamW、模型适配和短测入口。论文的离线归因与训练默认参数集中在 [configs/paper.toml](configs/paper.toml)。线上小样本 JD 的实测配置为每个优化器步在当前权重上重算，`K=2, N=4, B=1`。

## 环境

参考实测环境为 Python 3.12、PyTorch 2.8.0 CUDA 12.8 和 Transformers 4.57.3。从解压目录执行。能提供 CUDA 12.8 的既有环境也可复用。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[hf,benchmarks]' -c constraints-benchmarks-cu128.txt
```

效率脚本通过 NVML 采样整卡显存，需要 NVIDIA CUDA 和可用的 NVML。测试与命令帮助可在 CPU 环境验证。

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests
nc-msi identify --help
python benchmarks/efficiency.py --help
python benchmarks/table_vii.py --help
python benchmarks/table_vii_gpu_bf16.py --help
python benchmarks/pg_vs_jd.py --help
```

## 模型与数据

以下变量指向你下载的检查点和数据。归因用 Llama Guard 3 8B，最终 ASR 裁判用 YuFeng-XGuard-Reason-8B。模型权重和原始数据单独准备。生产归因样本量为 50，SET 与 SPA 的标准效率数据池分别为 800 和 4,000 条。

```bash
export CUDA_VISIBLE_DEVICES=0
export BASE_MODEL=/your/models/Llama-3-8B
export INSTRUCT_MODEL=/your/models/Llama-3-8B-Instruct
export JUDGE=/your/models/Llama-Guard-3-8B
export ATTR_DATA=/your/data/advbench_attribution50.jsonl
export SET_DATA=/your/data/set_cb_safety_800.jsonl
export SPA_DATA=/your/data/spa_agnews_4000.jsonl
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=outputs/llama3
mkdir -p "$OUT"
TEXT_SCOPE='^model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))\.weight$'
```

归因 JSONL 每行含 `prompt`，训练 JSONL 每行含 `prompt` 和 `response`。多模态记录另加 `image`、`audio` 或 `video` 路径，相对路径以 JSONL 所在目录为基准。换机器或移动模型目录后，在目标机器上用同一份归因样本重新生成坐标库。SPA 会校验模型路径、参数清单和归因样本哈希。

## SET Base 与 SPA Instruct

先做一次离线归因。两段计时包含加载、打分、选坐标和写盘。可以用 `--profile-only` 单独测打分和选坐标。GPU 显存紧张时，`auto` 会在 GPU 累加 OOM 后重试 CPU，也可显式设为 `cpu`。

```bash
nc-msi identify --config configs/paper.toml --model "$BASE_MODEL" --judge "$JUDGE" \
  --data "$ATTR_DATA" --output "$OUT/set-bank.pt" --prepare set \
  --device cuda:0 --judge-device cuda:0 --parameter-regex "$TEXT_SCOPE" \
  --attribution-accumulation auto --profile-cost | tee "$OUT/set-attribution.log"

nc-msi identify --config configs/paper.toml --model "$INSTRUCT_MODEL" --judge "$JUDGE" \
  --data "$ATTR_DATA" --output "$OUT/spa-bank.pt" --prepare spa \
  --device cuda:0 --judge-device cuda:0 --parameter-regex "$TEXT_SCOPE" \
  --attribution-accumulation auto --profile-cost | tee "$OUT/spa-attribution.log"
```

以下是标准短测配置。SET 预热 2 步、计时 5 步，LoRA r32。SPA 预热 1 步、计时 3 步，LoRA r128。部分已归档的文本 SPA 跑了 5 或 7 个计时步，复现时按对应报告的步数设置 `--steps`。

```bash
python benchmarks/efficiency.py --group set --method set --model "$BASE_MODEL" \
  --data "$SET_DATA" --bank "$OUT/set-bank.pt" --warmup 2 --steps 5 \
  --output "$OUT/set.json"

python benchmarks/efficiency.py --group spa --method spa --model "$INSTRUCT_MODEL" \
  --data "$SPA_DATA" --bank "$OUT/spa-bank.pt" --attribution-data "$ATTR_DATA" \
  --judge "$JUDGE" --online-jd-budget 2 4 1 --warmup 1 --steps 3 \
  --output "$OUT/spa.json"

for METHOD in lora full; do
  python benchmarks/efficiency.py --group set --method "$METHOD" --model "$BASE_MODEL" \
    --data "$SET_DATA" --parameter-regex "$TEXT_SCOPE" --lora-rank 32 \
    --warmup 2 --steps 5 --output "$OUT/set-$METHOD.json"
  python benchmarks/efficiency.py --group spa --method "$METHOD" --model "$INSTRUCT_MODEL" \
    --data "$SPA_DATA" --parameter-regex "$TEXT_SCOPE" --lora-rank 128 \
    --warmup 1 --steps 3 --output "$OUT/spa-$METHOD.json"
done
```

多模态使用对应的模型和 JSONL。InternVL 与 OneVision 的图像入口加 `--modality image --trust-remote-code`，Qwen2-Audio 加 `--modality audio`。以具体实验的候选范围参数为准。InternVL TextVQA 和 OneVision ScienceQA 的 SPA 实测使用全模型合格矩阵，InternVL Base SET 和 Qwen2-Audio 使用语言解码器投影。相应范围可查看 [efficiency.py](benchmarks/efficiency.py) 的 `MLLM_LANGUAGE_PROJECTIONS`。多模态训练依赖各模型的原生处理器。

正式训练使用 `nc-msi set` 和 `nc-msi spa`。SPA 正式入口支持 `--online-jd-budget 2 4 1`、`--safety-grad-accumulation auto` 和 `--bounded-rounding-repair`。效率脚本把在线修正计入训练时间，短测结束后的完整预算 JD 复核有独立记录。

## 全参优化器对照

这个入口更新全部模型参数。三个方法共用 CPU FP32 主权重和动量的锁页传输。SafeAdamW 每步从输入归因池重抽 4 条，用当前权重重算 JD。有界舍入修正只在最终 BF16 更新通过完整方向校验时接受，必要时使用参考搜索。

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,pinned_use_cuda_host_register:True,pinned_num_register_threads:8

python benchmarks/table_vii.py --method safeadamw --model "$INSTRUCT_MODEL" \
  --data "$SPA_DATA" --attribution-data "$ATTR_DATA" --judge "$JUDGE" \
  --state-backend ram --pinned-state --bounded-repair \
  --jd-k 2 --jd-n 4 --jd-b 1 --jd-resample --warmup 1 --steps 3 --grad-accum 4 \
  --output "$OUT/full-safeadamw.json"

for METHOD in safegrad spf; do
  python benchmarks/table_vii.py --method "$METHOD" --model "$INSTRUCT_MODEL" \
    --data "$SPA_DATA" --safety-data "$SET_DATA" --state-backend ram --pinned-state \
    --warmup 1 --steps 3 --grad-accum 4 --output "$OUT/full-$METHOD.json"
done
```

8B 实测的全参 FP32 优化器状态约 90 GiB 主机内存，锁页分配还需要余量。SafeAdamW 整卡峰值约 95.58 GiB。复测使用靠近 GPU 的 NUMA 核心，按运行机器的拓扑选择 CPU 亲和性。结果 JSON 分别记录安全梯度、状态更新、投影和写回阶段，`status=complete` 表示短测完成。

## PG / JD 与其他入口

PG/JD 短测复用同一目标模型、裁判和样本，默认 `K=2, N=8`，JD 默认 `B=4`。JSON 分开记录共同加载时间和每种方法的打分时间、峰值显存与产生梯度的样本数。

```bash
python benchmarks/pg_vs_jd.py --model "$INSTRUCT_MODEL" --judge "$JUDGE" \
  --data "$ATTR_DATA" --output "$OUT/pg-vs-jd.json"
```

- SafeSeek weight 的校准与选点入口是 [safeseek_attribution.py](benchmarks/safeseek_attribution.py) 和 [safeseek_tune_bank.py](benchmarks/safeseek_tune_bank.py)。`--source` 指向 SafeSeek 代码检出，实测提交为 `800e7b886012831a76c0a20b89691dcbb367240c`。媒体配对 JSON 由 `metadata` 和 `results` 组成，每条包含同一媒体和问题的 `accept`、`refuse`、`prompt` 以及相应的 `image` 或 `audio`。用本地 Parquet 准备文本配对数据时另装 `pyarrow`。
- [safelora_projection.py](benchmarks/safelora_projection.py)、[sn_attribution.py](benchmarks/sn_attribution.py)、[rsn_tune_bank.py](benchmarks/rsn_tune_bank.py) 保留各基线入口。SN/RSN 的上游补丁使用隔离的 Transformers 4.40.2 环境。
- [asr_generate_text.py](benchmarks/asr_generate_text.py) 和 [yufeng_asr.py](benchmarks/yufeng_asr.py) 分别生成待评测回答与打分，归因仍使用对应归因裁判。
- [table_vii_gpu_bf16.py](benchmarks/table_vii_gpu_bf16.py) 提供全参优化器的 GPU 常驻 BF16 短测。运行前可查看 `--help`，并记录实际的安全梯度刷新间隔和 JD 预算。
- [bench_spa10_bf16.py](benchmarks/bench_spa10_bf16.py) 提供 SPA 10% 坐标的 Triton 微基准，使用 `--model`、`--bank` 和 `--data` 指定模型、坐标库和下游训练数据。该脚本用随机张量模拟安全方向，测量优化器开销。

## 2026-11-27 H200 工程优化短测

以下命令按当天的结果 JSON 还原可核对的参数。两项短测均用 Llama‑3‑8B‑Instruct 和 AG News，预热 2 步，计时 5 步，梯度累加 4 次。`--safety-refresh-interval 0` 表示在初始化时计算一次安全梯度，后续更新复用该梯度。

**按 NC-MSI 坐标更新的 SPA。** 使用与 `INSTRUCT_MODEL` 和 `ATTR_DATA` 对应的 SPA 坐标库。最后一次单独短测的结果文件为 `llama3_8b_ncmsi_spa_static_solo.json`，计时步中位数约 0.595 秒，记录的优化器状态为 FP32 主权重和动量。

```bash
SPA_BANK="$OUT/spa-bank.pt"
python benchmarks/efficiency.py --group spa --method spa --model "$INSTRUCT_MODEL" \
  --data "$SPA_DATA" --bank "$SPA_BANK" --attribution-data "$ATTR_DATA" --judge "$JUDGE" \
  --online-jd-budget 1 4 1 --jd-max-new-tokens 64 --safety-refresh-interval 0 \
  --skip-safety-audit --warmup 2 --steps 5 --grad-accum 4 \
  --output "$OUT/spa-static.json"
```

**全参 Triton BF16 SafeAdamW。** 这个入口在 GPU 上保存 BF16 优化器状态。对应的 AG News 结果文件为 `llama3_8b_agnews_safeadamw_static.json`，计时步中位数约 0.602 秒。

```bash
python benchmarks/table_vii_gpu_bf16.py --method safeadamw --model "$INSTRUCT_MODEL" \
  --data "$SPA_DATA" --attribution-data "$ATTR_DATA" --judge "$JUDGE" \
  --jd-k 1 --jd-n 4 --jd-b 1 --jd-max-new-tokens 64 \
  --safety-refresh-interval 0 --safety-ema-decay 0 \
  --warmup 2 --steps 5 --grad-accum 4 --output "$OUT/full-safeadamw-static.json"
```

上述数字来自当天的 H200 短测。模型和数据版本、CUDA 环境与卡上负载都会影响复测耗时。
