# Lotus: Perplexity's minimalist LLM trainer, and applying it to Qwen4-35B-A3B

Dec 11, 2026 · @Sakil

## What Lotus is

Lotus is Perplexity's in-house framework for post-training very large mixture-of-experts (MoE) language models at up to 1M tokens of context, and coding agents wrote 100% of its code. It is not a model: it is the software that runs SFT and RL training across thousands of GPUs.

Lequn Chen (Perplexity, co-author of FlashInfer) presented it in the talk [Engineering a Minimalist LLM Trainer with Coding Agents](https://www.youtube.com/watch?v=HEF5Lo88FxI) at AgentSys, Seattle. The framework is not public yet; Chen says the methodology, agent workspace and code will be open-sourced soon.

| Attribute | Lotus |
| --- | --- |
| Training phase | Post-training: SFT and RL (all benchmarks are SFT) |
| Training method | Full-parameter (18 bytes of GPU memory per parameter); LoRA appears only as a baseline it beats |
| Target models | Multi-trillion-parameter MoE models; benchmarked on GLM-5.2, GLM-5.3-Flash, Qwen3.8-27B |
| Context length | Up to 1M tokens |
| Hardware | GB200/GB300 NVL72 racks; also B200 NVL8 nodes and Vera Rubin |
| Parallelism | eFSDP + expert parallelism (EP) + context parallelism (CP); no pipeline or tensor parallelism, no padding |
| Speed | 2.0–4.1× Megatron throughput on GB200 at 256K SFT |
| Team | Five people, with coding agents writing the code |

## Why Lotus was created

Existing frameworks had grown too complex to change quickly, and with agents writing code cheaply, checking correctness became the bottleneck. Chen names four pressures.

**1. Megatron and TorchTitan are hard to build on.**

- Every new model and feature lives in scattered repos, forks and PRs that take weeks to months to merge; most popular frameworks (such as Miles) keep their own Megatron fork.
- Each feature is easy alone. The hard part is checking it against every other feature, and the number of combinations grows exponentially.
- Most combinations are untested, so failures show up at runtime or, worst, as silently wrong results.
- Hundreds of tuning settings cost GPU hours for users and slow every new feature for developers.

**2. Post-training workloads have changed.**

- Input length changes with every batch, a single document can be 1M tokens, and short and long inputs are mixed.
- New architectures arrive constantly: sparse and linear attention, compressed KV caches, non-standard MoE.

**3. Hardware has changed.** GB200/GB300 NVL72 racks give a 72-GPU NVLink domain, where earlier systems (H100, H200) had 8.

**4. Agents made code cheap.** Time now goes into verifying that code is correct, so the framework must be small enough to verify quickly.

**Two features they judged harmful:**

| Removed | Why |
| --- | --- |
| Pipeline parallelism | Its idle "bubbles" need retuning for every model, hardware or dataset change. RL batches are too small to fill them. Megatron's fastest configs skip it anyway. It splits the model into parts that leak into optimizers and checkpointing, and forces weaker typing. |
| Input padding | Inference stopped padding in 2022. Padding wastes compute linearly in linear layers and quadratically in attention, and in MoE all pad tokens route to one expert, unbalancing the load. |

## How Lotus is built

Lotus uses only three kinds of parallelism on two device meshes: eFSDP plus expert parallelism for the MoE layers, and context parallelism for long inputs.

&#91;embedded content: Lotus parallelism layout · two meshes, three parallelisms\]

Every batch is packed, attention layers split long inputs across GPUs, and MoE work stays inside one rack's NVLink domain while experts are sharded across racks.

| Component | What it does | Why this choice |
| --- | --- | --- |
| Packing (no padding) | Joins documents of any length into one token stream | No wasted compute; no pad tokens flooding one expert |
| eFSDP | Shards each expert across racks; all-gathers it inside a rack at the layer boundary | Scales past one rack (a 1T model at 18 bytes per parameter exceeds one NVL72); about 4–5K tokens per GPU hides the communication |
| Expert parallelism (EP) | Spreads experts over the 72 GPUs of a rack | Existing EP and MoE kernels work unchanged |
| Context parallelism, All-Gather KV | Splits a 1M-token input over 32–64 GPUs; each all-gathers the full K and V | Uses PyTorch's built-in all-gather, no kernel changes, no head-count limit, gets cheaper as models shrink KV caches |
| KCP | Context parallelism for linear attention, also built on all-gather | One method covers softmax and linear attention |

**Other hardware.** On 8-GPU B200 nodes, Lotus runs context parallelism in two steps (NVLink spans only 8 GPUs) and needs more tokens per GPU per micro-batch. It reaches about 90% of GB200's per-GPU speed, close to the chips' raw difference (1,000 W vs 1.2 kW power cap).

**Results.**

- 2.0–4.1× Megatron throughput for 256K SFT on GB200; about 4× on GLM-5.3-Flash; Megatron does not run at 1M context.
- About 40% more end-to-end from agent-written kernels by NVIDIA's CAKE team.
- About 1.8× on early-access Vera Rubin hardware.
- Numerical bugs found in FlashAttention, PyTorch and Miles along the way.

## Steps Perplexity followed to build Lotus

The team set first-principles goals, deleted what did not pay for itself, and had agents build and benchmark every option while a human kept the design small. Chen gives no formal sequence, so the order below is reconstructed from the talk.

1. **Set the design goals.** Multi-trillion-parameter MoE models, 1M-token context, full use of the NVL72 network, little offloading to CPU memory.
2. **Delete what does not pay.** Remove pipeline parallelism, tensor parallelism and input padding.
3. **Size the problem.** At 18 bytes per parameter, a 1T model exceeds one rack, so the design must span racks; experts hold about 98% of the weights, so solve MoE first.
4. **Design the expert layout.** eFSDP shards experts across racks; expert parallelism keeps MoE work inside each rack with unchanged kernels.
5. **Pick long-context parallelism by experiment.** Agents built Ring Attention, Ulysses and All-Gather KV; benchmarks on the real workload chose All-Gather KV, extended to linear attention with KCP.
6. **Run the agent loop.** A for-loop calls the agent harness; work moves through `instructions/`, `questions/` and `notes/` folders.
7. **Build in layers with contracts.** Each component has a boundary and its own tests, so tests grow linearly (a checkpoint saver for N models and M storage backends needs N + M tests, not N × M).
8. **Lean on strong types.** Rust and Python, with enums, sum types and associated types, so invalid states cannot be written.
9. **Gate main with human review.** Agents prototype freely; Chen reviews code against the design and rules before merging, keeping one opinionated path and no new settings.
10. **Verify and benchmark.** Check numerics against references (finding bugs in FlashAttention, PyTorch and Miles); compare against Megatron and a LoRA service.
11. **Extend.** Two-step context parallelism for 8-GPU B200 nodes, agent-written kernels with NVIDIA CAKE, early Vera Rubin support.
12. **Open-source the method.** Release the methodology and agent workspace as a reference design.

&#91;embedded content: Lotus agent workflow · three folders, one human gate\]

Agents read your instructions, build and benchmark candidates, and pass only tested work to your review; questions and notes carry decisions back to you and context to the next session.

## Applying Lotus principles to fine-tune Qwen4-35B-A3B

You do not need Lotus itself (it is unreleased and built for racks of GB200s); apply its principles with PyTorch FSDP2, Hugging Face TRL and FlashAttention on one SageMaker node. Start with LoRA, and add complexity only where evaluation or profiling demands it.

By its name, Qwen4-35B-A3B is a MoE model with about 35B total and about 3B active parameters per token; confirm this on the model card. Approximate memory needs:

| Approach | GPU memory (approx.) | Example SageMaker instance |
| --- | --- | --- |
| QLoRA (4-bit base) | \~20 GB weights + activations | `ml.g6e` (L40S, 48 GB) |
| LoRA (BF16 base) | \~70 GB weights + activations | 1–2 × 80 GB GPUs, or `ml.p4de` / `ml.p5.48xlarge` |
| Full SFT | \~630 GB (18 bytes × 35B) | `ml.p5.48xlarge` (8 × H100) tight; 8 × H200/B200 comfortable |

&#91;embedded content: Qwen4-35B-A3B fine-tuning plan · 8 steps, 1 decision\]

Each step has a gate that must pass before the next; full SFT and extra parallelism are branches you take only when the evidence calls for them.

### Step by step

1. **Fix the setup (Lotus: first-principles goals, one opinionated path).** Write down method (LoRA first), max sequence length (for example 8K or 32K), instance type, BF16 weights with FP32 optimizer states, and loss on assistant tokens only. Do not expose these as tunable options.
2. **Pack the data (Lotus: no padding).** Concatenate examples into a fixed token budget per micro-batch with `position_ids` restarting per example, so FlashAttention's variable-length kernel keeps examples apart. In TRL: `SFTConfig(packing=True, padding_free=True)` with `attn_implementation="flash_attention_2"`. Gate: the packed batch gives the same loss as the examples run one by one.
3. **Load the model and check parity (Lotus: numerical correctness).** Load Qwen4-35B-A3B in BF16; on a small input, your training-path forward pass must match the plain Hugging Face model.
4. **Train a LoRA baseline (Lotus: simplest path that works).** TRL `SFTTrainer` + PEFT on one node; freeze the router at first. Log loss, tokens per second and per-expert token counts.
5. **Evaluate.** A held-out set of your own tasks plus MoE health: router auxiliary loss and how evenly tokens spread across experts.
6. **Full SFT only if LoRA falls short (Lotus: FSDP, no PP or TP).** Shard with PyTorch FSDP2 (`fully_shard` per decoder layer) plus activation checkpointing; with about 3B active parameters, compute per token is small and FSDP's communication is easy to hide.
7. **Add parallelism only when profiling demands it (Lotus: decide by benchmark).** Expert parallelism if MoE layers dominate step time; All-Gather KV context parallelism if you need contexts beyond about 32K. Have agents build each candidate, benchmark on your data, and keep only the winner.
8. **Deploy on SageMaker.** Merge or attach the LoRA adapter and serve the best checkpoint.

### Build it the Lotus way

Structure the trainer as small components with contracts, each tested alone:

```
data/        PackedBatch(input_ids, position_ids, labels)
model/       load Qwen4, apply LoRA or FSDP2
train/       step(batch) -> loss          (tested with fakes)
checkpoint/  export_weights() + StorageBackend(local | S3)
eval/        parity and quality checks
```

| Lotus principle | Your application |
| --- | --- |
| No padding | Packing with per-example `position_ids` |
| No pipeline or tensor parallelism | FSDP2 only; LoRA needs no sharding at all |
| One opinionated path | One config, values fixed in code, no tuning knobs |
| Decide by benchmark | Agents build candidates (LoRA rank, CP or not); keep the winner |
| Layered tests with fakes | Packing test, parity test, 2-layer tiny-model run, checkpoint round-trip |
| Strong types | Dataclasses or Pydantic for config and batches; enums such as `Method.LORA`; mypy or pyright in CI |
| Agent loop | `instructions/`, `questions/`, `notes/` folders; human review before merge |

## Caveats

- Lotus is not released; Chen calls it production-ready only for workloads like Perplexity's and offers it mainly as a reference design.
- Qwen4-35B-A3B's specs here are read from its name and were not checked against the model card; confirm Transformers, FlashAttention and PEFT support for its MoE layers before starting.
- Memory figures and instance suggestions are approximate and exclude activations; profile on your own sequence lengths.
- The talk's transcript is auto-generated, so a few quoted details may be slightly off.

## Sources

- [Engineering a Minimalist LLM Trainer with Coding Agents](https://www.youtube.com/watch?v=HEF5Lo88FxI), Lequn Chen, AgentSys 2026 (video, description and transcript)
- [Full AgentSys event recording](https://www.youtube.com/watch?v=R2nC9MUcgAU)
- Talk slides: lotus-agentsys-2026-11-17.pplx.app
