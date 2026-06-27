# VLM Box-Defect Benchmark — NVIDIA Brev H200

A plug-and-play pipeline to **serve 15 vision-language models one at a time on a single
H200, run them all against your conveyor-belt box images, and rank them by accuracy and
speed** so you can pick the one that drives the defect-rejection robotic arm.

Each model is served by [vLLM](https://docs.vllm.ai) behind an OpenAI-compatible API,
forced to return the *same* compact JSON — one **yes/no flag per defect** (`dent`,
`tear`, `bent_side`, `crushed_corner`, `hole`, `open_flap`, `water_damage`,
`label_issue`, `other`) and **nothing else** (no reasoning/confidence text, for speed) —
via guided decoding, benchmarked, then torn down to free the GPU for the next model.
The arm's decision is derived: `defective = any flag true`. That isolation keeps the comparison fair and lets you run quantized 70–90B
models that would never co-reside.

---

## TL;DR — get testing in 6 steps

On the rented **Brev H200 instance** (Linux):

```bash
git clone <this repo>  &&  cd NvidiaBrev      # or scp the folder up
bash setup.sh                                  # 1) installs vLLM + deps, HF login
source .venv/bin/activate
#  edit .env -> add HF_TOKEN (only needed for the gated Llama/Gemma/MiniCPM models)
python scripts/preflight.py                    # 2) checks GPU, vLLM, model access
#  3) copy your box images into data/images/
#  4) (optional) label them in data/ground_truth.csv  (see the .example file)
bash scripts/smoke_test.sh                     # 5) 1-model, 5-image sanity check
python run_all.py                              # 6) full 15-model sweep
```

Results land in **`results/leaderboard.md`** (ranked table) and **`results/summary.csv`**.

---

## What's in the box

```
NvidiaBrev/
├── setup.sh                  # one-shot env setup on the H200 (run first)
├── run_all.py                # ORCHESTRATOR: serve -> benchmark -> teardown -> rank
├── requirements.txt
├── .env.example              # HF_TOKEN, HF_HOME, port
├── config/models.yaml        # the 15-model roster + per-model vLLM settings
├── prompts/defect_detection.txt   # the inspection prompt (tune this!)
├── data/
│   ├── images/               # <- drop your box photos here
│   └── ground_truth.example.csv   # labeling format for accuracy scoring
├── scripts/
│   ├── preflight.py          # pre-run GPU / auth / model-access checks
│   └── smoke_test.sh         # fast single-model sanity check
├── src/
│   ├── config.py             # parse models.yaml -> ModelSpec + vLLM argv
│   ├── serve.py              # launch/health-check/kill a vLLM server (context mgr)
│   ├── client.py             # send image -> get parsed DefectResult
│   ├── schema.py             # the shared JSON schema (guided decoding)
│   ├── benchmark.py          # latency pass + throughput pass over the images
│   ├── metrics.py            # precision/recall/F1 + latency/throughput
│   └── report.py             # leaderboard.md + summary.csv
└── results/                  # generated: leaderboard, summary, raw preds, server logs
```

## The 15 models (all verified on Hugging Face, all fit the 141 GB H200)

| key | model | size | precision | gated |
|---|---|---|---|---|
| internvl3-78b-awq | OpenGVLab/InternVL3-78B-AWQ | 78B | AWQ | no |
| llama-3.2-90b-vision-fp8 | RedHatAI/Llama-3.2-90B-Vision-Instruct-FP8-dynamic | 90B | FP8 | no |
| qwen2.5-vl-72b-awq | Qwen/Qwen2.5-VL-72B-Instruct-AWQ | 72B | AWQ | no |
| internvl3-38b | OpenGVLab/InternVL3-38B | 38B | bf16 | no |
| qwen2.5-vl-32b | Qwen/Qwen2.5-VL-32B-Instruct | 32B | bf16 | no |
| gemma-3-27b-it | google/gemma-3-27b-it | 27B | bf16 | **yes** |
| mistral-small-3.1-24b | mistralai/Mistral-Small-3.1-24B-Instruct-2503 | 24B | bf16 | no |
| internvl3-14b | OpenGVLab/InternVL3-14B | 14B | bf16 | no |
| pixtral-12b | mistral-community/pixtral-12b | 12B | bf16 | no |
| gemma-3-12b-it | google/gemma-3-12b-it | 12B | bf16 | **yes** |
| llama-3.2-11b-vision | meta-llama/Llama-3.2-11B-Vision-Instruct | 11B | bf16 | **yes** |
| minicpm-v-2.6 | openbmb/MiniCPM-V-2_6 | 8B | bf16 | **yes** |
| internvl3-8b | OpenGVLab/InternVL3-8B | 8B | bf16 | no |
| qwen2.5-vl-7b | Qwen/Qwen2.5-VL-7B-Instruct | 7B | bf16 | no |
| qwen2.5-vl-3b | Qwen/Qwen2.5-VL-3B-Instruct | 3B | bf16 | no |

**Gated models** (Llama, Gemma, MiniCPM): open each model's HF page in a browser, click
"agree to license", then make sure your `HF_TOKEN` is in `.env`. If you skip this they'll
just be reported as failed and the sweep continues. To run only the open models:

```bash
python run_all.py --skip gemma-3-27b-it gemma-3-12b-it llama-3.2-11b-vision minicpm-v-2.6
```

## Labeling for accuracy (optional but recommended)

Without labels you get **speed-only** rankings (latency + throughput). To get
**precision / recall / F1**, create `data/ground_truth.csv`:

```csv
filename,defective,defect_types
box_0001.jpg,0,
box_0002.jpg,1,dent
box_0003.jpg,1,crushed_corner|tear
```

- `defective`: `1`/`0` (or true/false). This is the binary the arm acts on.
- `defect_types`: optional, `|`-separated, from the categories in
  `prompts/defect_detection.txt`.

For a robotic rejection arm, **recall** is the metric that matters most — a missed defect
ships a bad box — but watch **precision** so the arm doesn't toss good ones. The
leaderboard ranks by **F1** (the balance) and shows both.

## Common commands

```bash
# Fast first look: two small models, 20 images
python run_all.py --only qwen2.5-vl-7b internvl3-8b --max-images 20

# Full accuracy sweep with labels
python run_all.py --ground-truth data/ground_truth.csv

# Only the largest models
python run_all.py --only internvl3-78b-awq llama-3.2-90b-vision-fp8 qwen2.5-vl-72b-awq

# Crank concurrency to stress max throughput
python run_all.py --concurrency 32
```

Key flags: `--only` / `--skip` (subset), `--max-images N`, `--concurrency N`,
`--max-side PX` (image downscale, default 1024), `--max-tokens N`, `--port N`.

## How it works (and why it's fair)

1. `run_all.py` reads `config/models.yaml` and, for each enabled model, builds the exact
   `vllm serve …` command (`src/config.py`).
2. `src/serve.py` launches that server in its own process group, polls `/health` until
   ready, and **guarantees teardown** (kills the process group, waits for VRAM to free)
   even on crash — so models never contend for the GPU.
3. `src/benchmark.py` runs two passes per model:
   - **latency** (concurrency 1) → p50/p95 single-image latency + the predictions used
     for accuracy;
   - **throughput** (concurrency N) → images/sec under load.
   Warmup requests are excluded from timing.
4. Every model is constrained with the **same `guided_json` schema** (`src/schema.py`),
   so output shape is identical and parsing never depends on a model's prose habits.
5. `src/report.py` writes `summary.csv` + a ranked `leaderboard.md`. The report is
   rewritten after **every** model, so an interrupted sweep still gives you partial
   results.

## Tuning notes

- **The prompt is the biggest accuracy lever.** Edit `prompts/defect_detection.txt` to
  match your boxes, lighting, and the exact defects you care about. Re-run a couple of
  models to compare.
- **Context / memory:** `max_model_len` in `models.yaml` caps KV-cache memory. Lower it
  if a model OOMs; raise `gpu_memory_utilization` (default 0.90) toward 0.95 for headroom.
- **Latency vs. resolution:** higher `--max-side` = more image tokens = slower but
  potentially more accurate on small defects. 1024 is a good start; try 1280 for the
  accuracy leaders.
- **Going to production:** once you pick a winner, serve just that one model with the same
  `vllm serve` command (see its line in `results/server_logs/<key>.log`) and point your
  robot controller at `http://<instance>:8000/v1`. Use `confidence` to set a rejection
  threshold.

## Troubleshooting

| symptom | fix |
|---|---|
| `[FAIL]` gated model in preflight | accept the license on its HF page; set `HF_TOKEN` in `.env` |
| model "exited early" in server log | open `results/server_logs/<key>.log`; usually OOM (lower `max_model_len`) or missing license |
| `mistral-small-3.1-24b` won't load | remove the three `--*-format mistral` `extra_args` in `models.yaml` |
| out-of-memory on a 70B+ model | confirm it's the H200 (141 GB); lower `gpu_memory_utilization`/`max_model_len` |
| slow first request | that's warmup (CUDA graph / cache); it's excluded from the reported latency |
| all JSON failures for one model | it may ignore guided decoding — check `results/raw/<key>.jsonl`; lower priority anyway |

---

Built for: rent 1× H200 on Brev → drop in images → `python run_all.py` → pick the winner.
