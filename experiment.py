"""
ClinicalCoder-ICD10 — Domain fine-tuning for medical coding
===========================================================
Adapt Qwen2.5-1.5B-Instruct to assign ICD-10-CM diagnosis codes to
free-text clinical notes via SFT + LoRA (both from scratch).

Model   : Qwen/Qwen2.5-1.5B-Instruct  (1.54B params, float16)
Dataset : singhankit16/ICD-10-LLM-generated-Synthetic-Clinical-Note-G00-G99
          (apache-2.0, 3,325 notes across 665 nervous-system codes,
           same dataset as the public MedGemma-4B ICD-10 blog reference)
Scope   : Top-20 most-frequent 3-char chapter prefixes (e.g. G40, G43,
          G47, G57). Mirrors enterprise deployment — a neurology practice
          fine-tunes on its common code families, not the full 72k ICD-10.
Technique: SFT with response-token-only loss masking + LoRA rank-8
          on q_proj / v_proj. No PEFT / TRL / Unsloth.
Hardware : Apple M4 MPS, 16 GB unified memory.  Peak ~4 GB.

Why this project:
  Medical coding is the single most-cited enterprise LLM fine-tuning
  use case (Capital One, LTIMindtree, hyperion-consulting 2026 guides).
  72k codes → effectively a classification-over-generation task that
  benefits from domain adaptation far more than RAG.

Evaluation (both on held-out notes, identical decoding):
  • zero-shot baseline  — Qwen-Instruct with LoRA disabled
  • fine-tuned          — Qwen-Instruct with LoRA enabled
  Metrics:
    - Exact code match   (e.g. "G5772"  == ground truth, full subcode)
    - Chapter match      (first 3 chars, 20-way classification within scope)
"""
import os, json, time, re
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME   = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET_NAME = "singhankit16/ICD-10-LLM-generated-Synthetic-Clinical-Note-G00-G99"
DEVICE       = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE        = torch.float16
MAX_LEN      = 512
N_TRAIN      = 500
N_EVAL       = 100
LR           = 2e-4
N_STEPS      = 300
GRAD_ACCUM   = 2
NOTE_CHARS   = 1400   # pre-truncate raw clinical note to keep chat template intact
TOP_K        = 20     # restrict to top-K 3-char chapter prefixes (e.g. G40, G43)
LORA_RANK    = 8
LORA_ALPHA   = 16
LORA_DROP    = 0.05
GEN_TOKENS   = 16   # just enough for "ICD-10-CM Code: GXX.YY\n"
SEED         = 42
PLOTS_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")

torch.manual_seed(SEED); np.random.seed(SEED)
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── LoRA from scratch ─────────────────────────────────────────────────────────
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: int, dropout: float = 0.0):
        super().__init__()
        self.base    = base
        self.rank    = rank
        self.scale   = alpha / rank
        self.enabled = True
        in_f, out_f  = base.in_features, base.out_features
        dev = base.weight.device
        self.A = nn.Parameter(torch.randn(rank, in_f,  dtype=torch.float32, device=dev) * 0.02)
        self.B = nn.Parameter(torch.zeros(out_f, rank, dtype=torch.float32, device=dev))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        x32   = self.drop(x.to(torch.float32))
        delta = (x32 @ self.A.T @ self.B.T) * self.scale
        return out + delta.to(out.dtype)

def inject_lora(model, rank, alpha, dropout, targets=("q_proj", "v_proj")):
    trainable = []
    for full_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear): continue
        if not any(full_name.endswith(t) for t in targets): continue
        parts  = full_name.split(".")
        parent = model.get_submodule(".".join(parts[:-1]))
        layer  = LoRALinear(module, rank, alpha, dropout)
        setattr(parent, parts[-1], layer)
        trainable += [layer.A, layer.B]
    return model, trainable

def set_lora(model, enabled: bool):
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.enabled = enabled

# ── Dataset ───────────────────────────────────────────────────────────────────
def build_prompt(tokenizer, clinical_note: str) -> str:
    """Render the user turn only (no assistant) for generation-time prompting."""
    msgs = [{
        "role": "user",
        "content": (
            "Given the following clinical note, predict the ICD-10-CM "
            "diagnosis code:\n\n" + clinical_note
        ),
    }]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def build_full_text(tokenizer, clinical_note: str, code: str) -> tuple[str, str]:
    """Return (prompt_only_text, full_text) using the Qwen chat template."""
    code_dot = code[:3] + "." + code[3:] if len(code) > 3 else code
    target   = f"ICD-10-CM Code: {code_dot}"
    prompt   = build_prompt(tokenizer, clinical_note)
    full     = prompt + target + tokenizer.eos_token
    return prompt, full

def load_data(tokenizer):
    from collections import Counter
    print(f"Loading {DATASET_NAME} …")
    ds = load_dataset(DATASET_NAME, split="train")

    # Identify top-K 3-char chapter prefixes (e.g. G40, G43, G47, G57).
    prefixes = [c[:3] for c in ds["code"]]
    top_prefixes = [p for p, _ in Counter(prefixes).most_common(TOP_K)]
    top_set = set(top_prefixes)
    print(f"Top-{TOP_K} chapter prefixes: {', '.join(top_prefixes)}")

    ds = ds.filter(lambda x: x["code"][:3] in top_set)
    print(f"Filtered dataset: {len(ds)} notes across {TOP_K} chapters")

    ds = ds.shuffle(seed=SEED)
    total = min(N_TRAIN + N_EVAL, len(ds))
    ds = ds.select(range(total))
    # Pre-truncate raw text so tokeniser truncation never chops the chat template
    ds = ds.map(lambda x: {"clinical_note": x["clinical_note"][:NOTE_CHARS]})
    return ds.select(range(N_TRAIN)), ds.select(range(N_TRAIN, total)), top_prefixes

# ── SFT loss (response-only masking) ─────────────────────────────────────────
def sft_step(model, tokenizer, ex):
    prompt, full = build_full_text(tokenizer, ex["clinical_note"], ex["code"])
    p_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    f_ids = tokenizer(full,   return_tensors="pt", add_special_tokens=False,
                      max_length=MAX_LEN, truncation=True).input_ids.to(DEVICE)
    p_len = p_ids.shape[1]
    if f_ids.shape[1] <= p_len:                 # truncated past the answer
        return None
    set_lora(model, True)
    logits = model(f_ids).logits[:, :-1, :]     # (1, T-1, V)
    labels = f_ids[:, 1:].clone()               # (1, T-1)
    labels[:, :p_len-1] = -100                  # mask prompt tokens
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        labels.reshape(-1),
        ignore_index=-100,
    )
    return loss

# ── Evaluation ────────────────────────────────────────────────────────────────
CODE_RE = re.compile(r"([A-Z]\d{2}[A-Z0-9]*(?:\.[A-Z0-9]+)?)")

def normalise(code: str) -> str:
    """Strip dots and upper-case — compare 'G57.72' == 'G5772'."""
    return code.replace(".", "").upper().strip()

def extract_code(text: str) -> str:
    m = CODE_RE.search(text)
    return normalise(m.group(1)) if m else ""

@torch.no_grad()
def evaluate(model, tokenizer, eval_ds, use_lora: bool, label: str):
    set_lora(model, use_lora)
    exact, chapter, n = 0, 0, 0
    preds = []
    for i in range(len(eval_ds)):
        ex = eval_ds[i]
        prompt = build_prompt(tokenizer, ex["clinical_note"])
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False,
                        max_length=MAX_LEN, truncation=True).input_ids.to(DEVICE)
        out = model.generate(
            ids, max_new_tokens=GEN_TOKENS, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        pred = extract_code(gen)
        gt   = normalise(ex["code"])
        exact   += int(pred == gt)
        chapter += int(pred[:3] == gt[:3] and len(pred) >= 3)
        n += 1
        if i < 5:
            preds.append({"gt": gt, "pred": pred, "raw": gen.strip()[:60]})
        if DEVICE == "mps":
            torch.mps.empty_cache()
    print(f"  [{label}] exact={exact/n:.3f}  chapter={chapter/n:.3f}  ({n} samples)")
    for p in preds:
        print(f"    gt={p['gt']:<8} pred={p['pred']:<8} raw={p['raw']!r}")
    return {"exact": exact / n, "chapter": chapter / n, "n": n}

# ── Plots ─────────────────────────────────────────────────────────────────────
def save_plots(losses, baseline, finetuned, n_base, n_lora, elapsed):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    pct = 100 * n_lora / n_base
    fig.suptitle(
        f"ClinicalCoder-ICD10 — Qwen2.5-1.5B-Instruct  |  "
        f"LoRA rank-{LORA_RANK}  |  {n_lora:,} trainable ({pct:.3f}%)  |  "
        f"{elapsed:.1f} min",
        fontsize=10)

    ax = axes[0]
    def smooth(v, w=15):
        w = min(w, len(v)//3 or 1)
        return np.convolve(v, np.ones(w)/w, mode="valid"), w
    s, w = smooth(losses)
    ax.plot(losses, alpha=0.25, color="steelblue")
    ax.plot(range(w-1, len(losses)), s, color="steelblue", lw=2)
    ax.set_title("SFT Loss (response-token only)")
    ax.set_xlabel("Step"); ax.set_ylabel("cross-entropy")

    ax = axes[1]
    labels = ["Exact code", "Chapter (3-char)"]
    x = np.arange(len(labels)); w = 0.35
    b = [baseline["exact"],  baseline["chapter"]]
    f = [finetuned["exact"], finetuned["chapter"]]
    ax.bar(x - w/2, b, w, label="Zero-shot baseline", color="lightgray", edgecolor="black")
    ax.bar(x + w/2, f, w, label="Fine-tuned (LoRA)",  color="seagreen",  edgecolor="black")
    for i, (bi, fi) in enumerate(zip(b, f)):
        ax.text(i - w/2, bi + 0.01, f"{bi:.2f}", ha="center", fontsize=9)
        ax.text(i + w/2, fi + 0.01, f"{fi:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1); ax.set_ylabel("Accuracy")
    ax.set_title(f"Held-out accuracy ({baseline['n']} clinical notes)")
    ax.legend(loc="upper left")

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "clinical_coder_icd10.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Plot saved → {path}")

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print(f"Device : {DEVICE}")
    print(f"Model  : {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=DTYPE, low_cpu_mem_usage=True).to(DEVICE).eval()

    n_base = sum(p.numel() for p in model.parameters())
    model, lora_params = inject_lora(model, LORA_RANK, LORA_ALPHA, LORA_DROP)
    for n, p in model.named_parameters():
        p.requires_grad = any(x in n for x in [".A", ".B"]) and p.dtype == torch.float32
    n_lora = sum(p.numel() for p in lora_params)
    print(f"Base params    : {n_base/1e9:.3f}B")
    print(f"LoRA trainable : {n_lora:,}  ({100*n_lora/n_base:.4f}%)")

    train_ds, eval_ds, top_prefixes = load_data(tokenizer)
    print(f"Train : {len(train_ds)}   Eval : {len(eval_ds)}")

    print("\n── Zero-shot baseline (LoRA disabled) ─────────────────────────")
    baseline = evaluate(model, tokenizer, eval_ds, use_lora=False, label="baseline")

    optimizer = torch.optim.AdamW(lora_params, lr=LR, weight_decay=0.01)
    optimizer.zero_grad()

    losses = []
    idx    = list(range(len(train_ds))); np.random.shuffle(idx)
    t0     = time.time()
    print(f"\n── SFT training: {N_STEPS} steps (grad_accum={GRAD_ACCUM}) ──────────")
    for step in range(N_STEPS):
        ex = train_ds[idx[step % len(idx)]]
        loss = sft_step(model, tokenizer, ex)
        if loss is None: continue
        (loss / GRAD_ACCUM).backward()
        losses.append(loss.item())
        if (step + 1) % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            optimizer.step(); optimizer.zero_grad()
            if DEVICE == "mps":
                torch.mps.empty_cache()
        if step % 20 == 0:
            print(f"  step {step:3d} | loss={loss.item():.4f} | "
                  f"{(time.time()-t0)/60:.1f} min")

    train_min = (time.time() - t0) / 60
    print(f"\nTraining done in {train_min:.1f} min")

    print("\n── Fine-tuned evaluation (LoRA enabled) ───────────────────────")
    finetuned = evaluate(model, tokenizer, eval_ds, use_lora=True, label="finetuned")

    elapsed = (time.time() - t0) / 60
    save_plots(losses, baseline, finetuned, n_base, n_lora, elapsed)

    results = {
        "model": MODEL_NAME, "dataset": DATASET_NAME, "device": DEVICE,
        "base_params_B": round(n_base/1e9, 3),
        "lora_trainable_params": n_lora,
        "lora_pct": round(100*n_lora/n_base, 4),
        "lora_rank": LORA_RANK, "lora_targets": ["q_proj", "v_proj"],
        "top_k_chapters": TOP_K,
        "top_chapter_prefixes": top_prefixes,
        "n_train": len(train_ds), "n_eval": len(eval_ds),
        "n_steps": N_STEPS, "lr": LR, "max_len": MAX_LEN,
        "baseline_exact":    round(baseline["exact"], 4),
        "baseline_chapter":  round(baseline["chapter"], 4),
        "finetuned_exact":   round(finetuned["exact"], 4),
        "finetuned_chapter": round(finetuned["chapter"], 4),
        "delta_exact":   round(finetuned["exact"] - baseline["exact"], 4),
        "delta_chapter": round(finetuned["chapter"] - baseline["chapter"], 4),
        "training_minutes": round(train_min, 1),
        "total_minutes":    round(elapsed, 1),
        "portfolio_note": (
            "Domain fine-tuning for healthcare: Qwen2.5-1.5B + LoRA r-8 on "
            "synthetic clinical notes scoped to the top-20 most-frequent "
            "3-char ICD-10 chapter prefixes (G00-G99). Mirrors enterprise "
            "deployment (a neurology clinic fine-tunes on its common code "
            "families). Baseline vs fine-tuned measured on the same eval set "
            "with greedy decoding."
        ),
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out, "w") as f: json.dump(results, f, indent=2)
    print(f"\nResults → {out}")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()

