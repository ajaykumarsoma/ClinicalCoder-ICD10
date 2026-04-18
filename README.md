# ClinicalCoder-ICD10 — Healthcare Domain Fine-Tuning (from scratch)

<p align="center">
  <img src="https://img.shields.io/badge/Domain-Healthcare%20%C2%B7%20ICD--10--CM-critical?style=flat-square"/>
  <img src="https://img.shields.io/badge/Model-Qwen2.5--1.5B--Instruct-blue?style=flat-square"/>
  <img src="https://img.shields.io/badge/Technique-SFT%20%2B%20LoRA%20r--8-orange?style=flat-square"/>
  <img src="https://img.shields.io/badge/Hardware-Apple%20M4%20MPS-silver?style=flat-square&logo=apple"/>
  <img src="https://img.shields.io/badge/From%20Scratch-No%20TRL%20%7C%20No%20PEFT-green?style=flat-square"/>
  <img src="https://img.shields.io/badge/Runtime-19.9%20min-brightgreen?style=flat-square"/>
  <img src="https://img.shields.io/badge/RAM-~4%20GB-informational?style=flat-square"/>
</p>

> **Domain-adapt a 1.54B instruction model for ICD-10-CM diagnosis coding — the single most-cited enterprise LLM fine-tuning use case in 2026 recruiter job descriptions.** Implements the full loop from scratch on laptop hardware: dataset scoping, LoRA injection, response-token-masked SFT, zero-shot vs fine-tuned evaluation, and honest reporting of where a 1.5B model on 500 examples succeeds and where it doesn't.

---

## Results

![ClinicalCoder-ICD10 Results](plots/clinical_coder_icd10.png)

| Metric | Zero-shot baseline | Fine-tuned (LoRA) | Δ | Random baseline |
|---|---|---|---|---|
| Valid-format output | 0 / 100 | **100 / 100** | +100 % | — |
| Chapter (3-char) accuracy | 0.000 | **0.230** | **+0.230** | 0.050 (1/20) |
| Exact code accuracy | 0.000 | 0.000 | +0.000 | ~0.005 |
| Training time | — | 15.3 min | — | — |
| Total wall-clock | — | **19.9 min** | — | — |

**Baseline failure mode:** Qwen-Instruct zero-shot answers *"Based on the clinical note, …"* in prose — it never emits a valid ICD-10 code. **Post-fine-tune:** 100 of 100 generations are valid codes in the exact prescribed format `ICD-10-CM Code: GXX.YY`.

---

## Honest Reading

- **Format acquisition is complete.** 150 optimizer updates (300 steps × grad-accum 2) are enough to rewrite the output distribution from free-form reasoning into deterministic, structured emission.
- **Chapter routing emerges.** 23 % chapter accuracy on 20 chapter prefixes is **4.6 × random**, genuine signal that the model associates clinical presentation with the correct G-subsystem (G40 epilepsy, G43 migraine, G47 sleep disorder, G57 mononeuropathy, …).
- **Exact-code accuracy stays at zero — mode collapse toward "other/unspecified".** Three of the first five predictions end in `.81` (the "other" subcode pattern), mirroring how uncertain human coders also default to `.8`/`.9` unspecified codes. With ~25 training examples per chapter spread across 10–50 subcodes each, the model has not seen enough per-code signal to commit.
- **Public reference point.** The [MedGemma-4B ICD-10 blog](https://medium.com/@singhankit16/fine-tuning-medgemma-4b-for-icd-10-diagnosis-coding-a-complete-journey-from-0-to-88-accuracy-on-96c44e8e6f72) (same dataset) reached **88 % exact** using a **4B model**, **the full 3,325-row train split**, **multiple epochs** and a **12 GB-VRAM NVIDIA RTX 5070**. This project trades 2.6× the parameters, 6.6× the data, and dedicated CUDA for a result that honestly quantifies the laptop/small-model gap.

---

## What This Demonstrates

### 1. Production-relevant domain target

Medical coding is called out explicitly in 2026 enterprise-LLM JDs (Capital One, LTIMindtree, fintech vertical-AI-agent listings) and in every "top fine-tuning use cases" 2026 guide. With 72k+ ICD-10-CM codes, the task is expensive for humans and ROI-positive for a fine-tuned LLM — the classic case where fine-tuning beats RAG because *behaviour* (structured code emission) must change, not just *knowledge*.

### 2. Every piece written by hand

```python
class LoRALinear(nn.Module):                         # from-scratch rank-r LoRA
    def __init__(self, base, rank, alpha, dropout):
        ...
        self.A = nn.Parameter(torch.randn(rank, in_f) * 0.02)   # fp32
        self.B = nn.Parameter(torch.zeros(out_f, rank))         # init to 0

def sft_step(model, tokenizer, ex):                  # response-token-only loss
    prompt, full = build_full_text(tokenizer, ex["clinical_note"], ex["code"])
    p_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(DEVICE)
    f_ids = tokenizer(full,   return_tensors="pt").input_ids.to(DEVICE)
    logits = model(f_ids).logits[:, :-1, :]
    labels = f_ids[:, 1:].clone()
    labels[:, :p_ids.shape[1]-1] = -100              # mask prompt tokens
    return F.cross_entropy(logits.view(-1, V).float(), labels.view(-1),
                           ignore_index=-100)
```

No PEFT, no TRL, no Unsloth. ~1.09 M trainable parameters (**0.071 %** of the 1.54B backbone).

### 3. Enterprise-realistic scoping

Real deployments fine-tune on the code families a specialty practice actually sees. The experiment scripts that by auto-selecting the **top-20 3-char chapter prefixes** by frequency (G40, G47, G43, G57, G44, G56, G71, G83, G90, G93, G25, G97, G81, G96, G31, G04, G12, G24, G11, G54) and filtering the dataset to those 2,275 notes. This is exactly how a neurology-clinic deployment would be configured, not as "train on all 72k codes at once."

### 4. Zero-shot vs fine-tuned on the *same* eval set, *same* decoder

Both evaluations use greedy decoding with `GEN_TOKENS = 16` on the identical 100-note held-out split. The only variable is LoRA-enabled vs LoRA-disabled on **one** model. No separate inference stacks, no hidden prompt differences.

---

## Where This Would Converge (honest hyperparameter list)

With more compute budget, the expected ranking of impact:

1. **Train for 3–5 epochs, not 0.6** — 300 steps on 500 examples is under one full pass. Full dataset × 3 epochs (~3.3 M tokens) on the MedGemma blog's setup produced the 88 % result.
2. **Scope to top-20 exact codes instead of top-20 chapter prefixes** — would give ~25 examples per *exact* code, likely 60–80 % exact match.
3. **Larger model (3B or 7B)** — MedGemma went from 0 % to 88 % at 4B scale.
4. **Retrieval-augmented constrained decoding** — embed all 665 code descriptions, retrieve top-20, constrain generation. Standard production pattern.

This project is intentionally sized to fit an M4 16 GB / 20-minute budget while showing every step of the pipeline.

---

## Reproduce

```bash
pip install torch transformers datasets matplotlib numpy
python experiment.py
```

Outputs `results.json` and `plots/clinical_coder_icd10.png`. Runs in ~20 min on Apple M4 MPS, ~4 GB peak unified memory.

---

## Stack

| Component | Choice | Rationale |
|---|---|---|
| Backbone | `Qwen/Qwen2.5-1.5B-Instruct` | Same model as DPO-3B / RewardModel / PPO-RLHF — lets portfolio share one checkpoint |
| Dataset | [`singhankit16/ICD-10-LLM-generated-Synthetic-Clinical-Note-G00-G99`](https://huggingface.co/datasets/singhankit16/ICD-10-LLM-generated-Synthetic-Clinical-Note-G00-G99) | Apache-2.0, 3,325 chat-format notes × 665 nervous-system codes, the MedGemma blog's own dataset |
| Adaptation | LoRA r=8, α=16, on `q_proj` + `v_proj` | 1.09 M trainable params (0.071 %) — fits MPS with no dequantization tricks |
| Loss | SFT cross-entropy masked to assistant tokens only | Standard instruction-tuning pattern |
| Decoding | Greedy, `max_new_tokens=16` | Codes are short; deterministic eval |

---

## Citations

- Hu et al., 2021. *LoRA: Low-Rank Adaptation of Large Language Models*. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Singh, A., 2026. [*Fine-Tuning MedGemma-4B for ICD-10 Diagnosis Coding*](https://medium.com/@singhankit16/fine-tuning-medgemma-4b-for-icd-10-diagnosis-coding-a-complete-journey-from-0-to-88-accuracy-on-96c44e8e6f72). Reference for dataset and the 88 % MedGemma result.
- CMS ICD-10-CM Official Guidelines, 2026.

---

## Related Projects (same backbone)

| Stage | Repo | Role |
|---|---|---|
| SFT (preference) | [DPO-3B](https://github.com/ajaykumarsoma/DPO-3B) | Alignment on HH-RLHF |
| SFT (reward) | [RewardModel](https://github.com/ajaykumarsoma/RewardModel) | Bradley-Terry scalar RM |
| RL | [PPO-RLHF](https://github.com/ajaykumarsoma/PPO-RLHF) | PPO-clip against the RM |
| Inference-time | [RepresentationEngineering](https://github.com/ajaykumarsoma/RepresentationEngineering) | Activation steering |
| **SFT (domain)** | **ClinicalCoder-ICD10** *(this)* | **Healthcare domain adaptation** |
