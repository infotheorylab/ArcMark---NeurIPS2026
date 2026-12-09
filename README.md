# ArcMark: Distortion-Free Multi-Byte LLM Watermark via Optimal Transport

Code for the paper *ArcMark: Distortion-Free Multi-Byte LLM Watermark via Optimal Transport*
by Atefeh Gilani, Sajani Vithana, Carol Xuan Long, Oliver Kosut, Lalitha Sankar and Flavio P. Calmon
([arXiv:2602.07235](https://arxiv.org/abs/2602.07235)).

ArcMark embeds a multi-bit message into LLM-generated text without changing the model's output
distribution. Each message is mapped to a codeword with a linear code. At every step, the
next-token distribution is coupled through entropic optimal transport (Sinkhorn) with a target
angle on the unit circle, and that angle is determined by the codeword symbol and a shared key.
The decoder recovers the message from angular distances alone. See [`math.md`](math.md) for the
full specification.

## Getting started

Requires Python ≥ 3.11, [uv](https://docs.astral.sh/uv/), and a CUDA GPU for the experiments
(the message decoder used for the paper results runs on GPU).

```bash
git clone <this repository> && cd <repository>
uv sync --extra dev                        # creates .venv from the pinned uv.lock
uv run pytest tests/ -q -m "not slow"      # fast unit tests, no model downloads

cp .env.example .env                       # add your Hugging Face token (needed for Llama 3.1)
source .env

bash scripts/setup_mpac.sh                 # optional: fetches the MPAC baseline into external/
```

`pip install -e ".[dev]"` also works if you don't use uv, but versions are then not pinned.

## Quick start

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from arcmark import ArcMarkConfig, ArcMarkLogitsProcessor, RandomLinearCode, decode_with_code

model = AutoModelForCausalLM.from_pretrained("gpt2")
tok = AutoTokenizer.from_pretrained("gpt2")

cfg = ArcMarkConfig(top_k=50, sinkhorn_reg=0.05)
code = RandomLinearCode.build(num_messages=256, codeword_length=100, alphabet_size=256, seed=12345)

proc = ArcMarkLogitsProcessor(vocab_size=tok.vocab_size, alphabet_size=256,
                              num_keys=64, seed=42, config=cfg)
inputs = tok("The quick brown fox", return_tensors="pt")
proc.set_trial(codeword=code.encode(42), prompt_length=inputs.input_ids.shape[1])
out = model.generate(**inputs, logits_processor=[proc],
                     **proc.default_generate_kwargs(max_new_tokens=100))

res = decode_with_code(out[0, inputs.input_ids.shape[1]:], vocab_size=tok.vocab_size,
                       num_keys=64, seed=42, code=code, config=cfg)
print(res.message_idx)   # expected: 42
```

[`examples/arcmark_tutorial.ipynb`](examples/arcmark_tutorial.ipynb) has a longer walkthrough.

## Reproducing the paper

Each paper experiment has a config file in [`configs/`](configs/) holding the settings used in
the paper, and a Slurm wrapper in [`scripts/slurm/`](scripts/slurm/) that runs it on one GPU.
Pass the config with `CONFIG=`; any other variable passed with `--export` overrides the config.
Submit from the repository root.

| Paper result | Config | Slurm wrapper | Script |
|---|---|---|---|
| Message accuracy (Fig. 1, 3, 5, 6), perplexity (Tables 1, 5), back-translation (Fig. 4, Tables 3, 4) | `main_eval.env` | `submit_arcmark_eval_all.sh` (one run); `submit_arcmark_all_jobs.sh` (all 3 models × 4 payloads) | `run_evaluation_all_attack.py` |
| Side-information ablation (Fig. 7) | `r_ablation.env` | `submit_arcmark_eval_all.sh` | `run_evaluation_all_attack.py` |
| MPAC reference baseline | `mpac.env` | `submit_mpac_eval.sh`, `submit_mpac_all_jobs.sh` | `run_mpac_evaluation.py` |
| Q&A on SQuAD v2 (Table 6) | `qa.env` | `submit_qa_eval.sh` | `run_qa_evaluation.py` |
| Code completion on LCC (Table 7) | `lcc.env` | `submit_lcc_eval.sh` | `run_lcc_evaluation.py` |
| HumanEval pass@5 (Table 8) | `humaneval.env` | `submit_humaneval_eval.sh` | `run_humaneval_evaluation.py` |
| Zero-bit detection (Table 9) | `zerobit.env` | `submit_zerobit_eval.sh` | `run_zerobit_detection.py` |

Examples:

```bash
# One run: Qwen3-8B, 2-byte payload, paper settings
sbatch --export=ALL,CONFIG=configs/main_eval.env,MODEL=Qwen/Qwen3-8B,BITS=16 \
    scripts/slurm/submit_arcmark_eval_all.sh

# Every model x payload in the main evaluation (12 jobs)
bash scripts/slurm/submit_arcmark_all_jobs.sh

# Downstream task on Llama 3.1
sbatch --export=ALL,CONFIG=configs/qa.env,MODEL=meta-llama/Llama-3.1-8B-Instruct \
    scripts/slurm/submit_qa_eval.sh
```

The `#SBATCH` headers request one GPU on a partition named `gpu`; change the partition (and add
`--account` if your cluster needs one) to match your cluster.

**Without Slurm**, call the scripts directly on a GPU machine with the same settings, e.g.

```bash
uv run python experiments/scripts/run_evaluation_all_attack.py --model Qwen/Qwen3-8B --bits 16 \
    --num-keys 64 --methods none arcmark bimark --attacks none french --attack-ratios 0.1 0.2 0.3
```

Run any script with `--help` for all options, or `--quick` for a small smoke test.

Results are written to `experiments/results/` (one folder per run, with per-trial and summary
CSVs and plots). To re-render plots from a finished run:

```bash
uv run python experiments/scripts/plot_from_summary.py experiments/results/<run_dir>
```

**Runtime:** one 2-byte run with 200 prompts on Qwen3-8B (no watermark, ArcMark and BiMark,
plus French back-translation at three ratios) took about 2 h 50 min on a single GPU. Runtime
scales roughly linearly with the number of prompts.

### Experimental setup

- **Models:** `meta-llama/Llama-3.1-8B-Instruct`, `Qwen/Qwen3-8B`, `mistralai/Mistral-7B-Instruct-v0.3`
- **Prompts:** C4 RealNewsLike validation split
- **Sampling:** temperature 1.0, top-k 50, up to 300 new tokens (evaluated at 50, 100, …, 300)
- **Payloads:** 1–4 bytes (8, 16, 24, 32 bits); alphabet p = 256, d = ⌈k/8⌉
- **Keys:** a 31-bit secret per prompt; per-token side information from SHA-256 of the normalized text of the previous 3 tokens
- **Attack:** sentence-level back-translation through Helsinki-NLP Opus-MT (en→fr→en), with each sentence attacked with probability 0.1, 0.2 or 0.3

Llama 3.1 is a gated model on Hugging Face: request access on its model page and set `HF_TOKEN`.

## Repository layout

```
configs/              paper settings for each experiment
src/arcmark/          ArcMark implementation
  config.py             ArcMarkConfig (OT solver and key-generation settings)
  geometry.py           circle geometry, permutations, cost matrices
  sinkhorn.py           entropic OT solver and vocabulary restriction
  keygen.py, side_info.py  shared-key / side-information derivation
  processor.py          ArcMarkLogitsProcessor (HF LogitsProcessor, fixed codebook)
  hash_column_code.py   context-hashed linear code + efficient GPU decoder (used in experiments)
  hash_column_processor.py  LogitsProcessor for the hash-column code
  efficient_random_linear_code.py  nested GPU/CPU decoder for linear codes
  coding.py             ChannelCode / RandomLinearCode
  symbol_decoder.py     token → angle estimates
  message_decoder.py    angle estimates → message
  metrics.py            accuracy, BER, perplexity
src/bimark/           BiMark baseline (Feng et al., 2025)
experiments/scripts/  experiment runners and plotting
scripts/slurm/        Slurm wrappers for each experiment
scripts/setup_mpac.sh fetches the MPAC baseline into external/
tests/                unit and integration tests
```

## Citation

```bibtex
@article{gilani2026arcmark,
  title   = {ArcMark: Distortion-Free Multi-Byte LLM Watermark via Optimal Transport},
  author  = {Gilani, Atefeh and Vithana, Sajani and Long, Carol Xuan and Kosut, Oliver and Sankar, Lalitha and Calmon, Flavio P.},
  journal = {arXiv preprint arXiv:2602.07235},
  year    = {2026}
}
```
