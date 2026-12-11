# Stencil SFT

Stencil turns a fictional print-shop request into a three-word program. The model has to prepare the material, select the ink, and choose the finishing station. It learns from print jobs that omit three entire material–finish combinations. The benchmark asks whether a small instruction-tuned LLM can compose those operators on held-out jobs after a short adapter update.

```text
Print on paper in gold with an emboss finish. The stock is damp.
FAN GOLD STAMP
```

## Reproduce the benchmark

Use Python 3.11 or later and a compatible PyTorch CPU wheel. The reference run used Python 3.14, PyTorch 2.14.1+cpu, Transformers 4.57.6, and one CPU thread. The first run downloads the pinned public SmolLM2 checkpoint. Set `--base` to a local snapshot of that revision for offline training, evaluation, or verification. The loader verifies the SHA-256 of local model weights. The base checkpoint is 269 MB in its published safetensors form and uses about 538 MB of parameter storage in FP32.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m stencil_sft --threads 1 run
python -m stencil_sft --threads 1 evaluate results/rank-8.safetensors
python -m stencil_sft --threads 1 verify
python -m stencil_sft.report results/benchmark.json runs/stencil-report.html
python -m unittest discover -s tests -v
```

`run` writes both adapters and `benchmark.json` under `runs/stencil/`. `evaluate` restores the selected adapter and writes `runs/replay.json`. `verify` compares the cached computation to a native Hugging Face Llama forward and writes `runs/verification.json`.

## Try your own request

```sh
python -m stencil_sft predict --adapter results/rank-2.safetensors "Print on foil in blue with a matte finish. The stock is dry."
python -m stencil_sft predict --adapter results/rank-2.safetensors --constrained "Print on foil in blue with a matte finish. The stock is dry."
```

The JSON includes the raw continuation, syntax validity, and parsed operators. Omit `--adapter` to run the frozen model. Default prediction uses the benchmark's unrestricted greedy decoder. `--constrained` masks next tokens using prefixes of all 36 possible three-operator programs and permits EOS only after a complete program. It applies only the syntax rules. On this foil request the frozen model changes from prose to the syntactically valid `FAN GOLD STAMP`. Rank 2 produces `SEAL BLUE SET` in both modes, while rank 8 produces `FAN BLUE SET` in both modes.

## Dataset and splits

The corpus enumerates 54 unique jobs from three sheet materials, three finishes, three inks, and two moisture conditions. Damp paper is the only exception to the default material preparation. This creates a small conditional rule within an otherwise factorized language-to-program task. The corpus, program interpreter for scoring, and model prompts are in [`stencil_sft/corpus.py`](stencil_sft/corpus.py).

| Split | Requests | What changes |
| --- | ---: | --- |
| Training | 108 | All 36 jobs from six material–finish pairs. Each job has three phrasings. |
| Held-out wording | 36 | The same 36 job tuples use a fourth phrasing absent from training. |
| Held-out composition | 18 | The paper–emboss, foil–matte, and linen–gloss pairs are absent from training in every phrasing. They use a seen request template. |

Each atomic material, finish, ink, and moisture value appears in training. The composition split isolates unseen pairings of these familiar values. The wording split measures prompt-template sensitivity on familiar job tuples. The same operator instructions appear in every arm's system prompt, including the frozen baseline.

## Training mechanics

- **Backbone.** `HuggingFaceTB/SmolLM2-135M-Instruct`, pinned to `12fd25f77366fa6b3b4b768ec3050bf629380bac`. The complete pretrained checkpoint stays frozen. Only adapter matrices are serialized with this repo. [SmolLM2 model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) · [Pretraining report](https://arxiv.org/abs/2502.02737)
- **Adapters.** All seven attention and MLP linear projections in each of the final four blocks receive `Wx + 2B(Ax)`. `A` starts with Kaiming initialization and `B` starts at zero, so insertion preserves the original function. Rank 2 and rank 8 use the same scaling, batch order, update count, optimizer, and decoding budget. [Hu et al., LoRA](https://arxiv.org/abs/2106.09685)
- **Objective.** Given a chat-formatted prompt `p` and a target program `y`, the loss is `mean_t ‑log P(y[t] | p, y[:t])`, including the assistant end token. All prompt and padding positions carry PyTorch's `-100` ignore sentinel. The final norm is applied to the suffix activations and the vocabulary projection runs only at supervised positions.
- **Prefix caching.** Each right-padded teacher-forced sequence passes through transformer blocks 0–25 once. The cached tensor at block 26 is detached. Every optimization step recomputes blocks 26–29 with the current LoRA matrices. Rotary positions are shared across stages. Because attention is causal and padding follows all scored positions, right padding cannot affect a scored activation. This cache accelerates repeated training and teacher-forced evaluation. Free generation uses the standard model and its KV cache.
- **Verification.** The `verify` command compares full-vocabulary logits at supervised positions with the native Hugging Face forward, before and after a real adapter step. It checks for nonzero adapter updates, absent backbone gradients, and identical SHA-256 fingerprints over named FP32 backbone tensors before and after optimization.

## Benchmark protocol

All three arms use greedy autoregressive generation under the same maximum of 12 new tokens. The vocabulary is unrestricted. The evaluator retains the complete continuation and checks its syntax, the exact target string, and the three parsed operator values. Parsed fields can earn credit individually only when the complete output is a valid Stencil program. The held-out completion NLL uses teacher forcing, sums over supervised tokens, and normalizes once by the total token count for the split. Qualitative examples and all per-request outcomes are in the results JSON.

## Reference results

Clone the repo and open [`results/report.html`](results/report.html) to inspect every raw continuation, compare models by split, and see measured training loss curves. The report is a single offline HTML file generated from [`results/benchmark.json`](results/benchmark.json).

![Stencil benchmark with three models, raw program completions, and adapter loss curves](results/preview.png)

| Arm | Trainable parameters | Valid programs, all held-out | Correct, held-out wording | Correct, held-out composition | Composition NLL ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen base | 0 | 0/54 | 0/36 | 0/18 | 6.5899 |
| LoRA rank 2 | 81,408 | 54/54 | 4/36 | 6/18 | 0.4919 |
| LoRA rank 8 | 325,632 | 54/54 | 11/36 | 0/18 | 0.4195 |

Seed 123, 72 AdamW updates per arm, batch size 6, and one CPU thread. Building the shared cache took 55.59 seconds. Rank-2 and rank-8 optimization took 63.24 and 59.96 seconds. Adapter parameters account for 0.061% and 0.242% of the 134,515,008 pretrained parameters.

The rank-8 model got every ink and finishing operator right in the composition split. It chose the wrong preparation operator in all 18 jobs. For the dry blue-ink foil job with a matte finish, it generated `FAN BLUE SET` where the required program was `SEAL BLUE SET`. `FAN` belongs to damp paper. Rank 2 correctly handled all six foil–matte requests and failed the two other held-out material–finish pairs. Grammar validity and teacher-forced NLL would both miss the complete rank-8 preparation failure. These counts show a failure mode for this particular training recipe and seed.

The real-backbone [`verification record`](results/verification.json) reports maximum cached-vs-native logit deltas of `4.20e-5` before adaptation and `3.24e-5` after one adapter step. All 56 adapter tensors changed and the frozen backbone digest stayed identical.

The corpus is synthetic, with one optimizer seed and two controlled forms of distribution shift. The wording split shares job tuples with training. Its scores characterize interpolation across request forms. The composition split is the stricter test of operator recombination. A deterministic compiler is sufficient for this finite specification. The research question is how adapter capacity changes an LLM's learned behavior under these fixed conditions.
