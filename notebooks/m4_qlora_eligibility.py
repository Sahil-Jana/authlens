# ruff: noqa  (notebook source: cell-style script, built into the .ipynb by build_m4_notebook.py)
# %% [markdown]
# # M4: QLoRA fine-tune for patient-trial eligibility (eligible vs excluded)
# Qwen3-1.7B (Apache-2.0) + 4-bit QLoRA, `AutoModelForSequenceClassification`, 1 epoch, seed 42.
# Train/val: TREC CT 2021 (val split BY TOPIC). Test: TREC CT 2022 (used once, here, for the final comparison).
# Reference "no fine-tuning": the base model scored zero-shot (see cell 4).
# Set `SMOKE = True` for a ~50-step pipeline check.

# %%
SMOKE = False  # <- toggled by the push helper; True = 50 steps + tiny eval, same code path
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # one GPU: simpler, and the free T4 x2 is not needed
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import subprocess
import sys

subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "-U",
        "peft",
        "bitsandbytes",
        "accelerate",
        "transformers",
    ],
    check=True,
)

# %%
import gc
import glob
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

assert torch.cuda.is_available(), "No GPU: enable the GPU accelerator for this notebook"
SEED = 42
set_seed(SEED)
MODEL = "Qwen/Qwen3-1.7B"
MAX_LEN = 768
OUT = Path("/kaggle/working/m4_outputs")
OUT.mkdir(parents=True, exist_ok=True)
GPU = torch.cuda.get_device_name(0)
print("GPU:", GPU, "| torch", torch.__version__, "| transformers", transformers.__version__)
LABELS = ["eligible", "excluded"]  # id 0 / 1; "excluded" is the positive class for F1


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert len(hits) == 1, f"expected exactly one {name} under /kaggle/input, got {hits}"
    return hits[0]


def read(name):
    return [json.loads(line) for line in open(find(name), encoding="utf-8")]


train, val, test = read("train.jsonl"), read("val.jsonl"), read("test_2022.jsonl")
subset_keys = {(r["topic_id"], r["nct_id"]) for r in read("subset200_2022.jsonl")}
assert (
    len(subset_keys) == 200
    and sum((r["topic_id"], r["nct_id"]) in subset_keys for r in test) == 200
)
assert not ({r["topic_id"] for r in train} & {r["topic_id"] for r in val}), (
    "val must be split by topic"
)
assert all(r["year"] == 2021 for r in train + val) and all(r["year"] == 2022 for r in test)
print(len(train), len(val), len(test), "(train / val / test)")
if SMOKE:
    random.Random(SEED).shuffle(train)
    val = random.Random(SEED).sample(val, 64)

tok = AutoTokenizer.from_pretrained(MODEL)
assert tok.pad_token is not None
lens = [len(tok(r["text"])["input_ids"]) for r in random.Random(SEED).sample(train, 300)]
print(f"train text tokens: median {np.median(lens):.0f}, p95 {np.percentile(lens, 95):.0f}, "
      f"over {MAX_LEN}: {np.mean(np.array(lens) > MAX_LEN):.1%}")  # fmt: skip


# %%
def metrics(y, p, groups=None, n_boot=2000):
    """y, p: 0/1 arrays (1 = excluded). Bootstrap 95% CI over pairs (and over topics if groups)."""
    y, p = np.asarray(y), np.asarray(p)

    def one(y, p):
        tp, fp, fn = (
            ((p == 1) & (y == 1)).sum(),
            ((p == 1) & (y == 0)).sum(),
            ((p == 0) & (y == 1)).sum(),
        )
        tn = ((p == 0) & (y == 0)).sum()
        rec1, rec0 = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
        return {"accuracy": float((tp + tn) / len(y)), "balanced_accuracy": float((rec1 + rec0) / 2),
                "f1_excluded": float(2 * tp / max(2 * tp + fp + fn, 1))}  # fmt: skip

    out = {"n": int(len(y)), **one(y, p)}
    rng = np.random.default_rng(SEED)

    def boot(draw):
        vals = [one(y[i], p[i]) for i in (draw() for _ in range(n_boot))]
        return {
            k: [float(np.percentile([v[k] for v in vals], q)) for q in (2.5, 97.5)] for k in vals[0]
        }

    out["ci95_pairs"] = boot(lambda: rng.integers(0, len(y), len(y)))
    if groups is not None:
        g = np.asarray(groups)
        members = {t: np.where(g == t)[0] for t in np.unique(g)}
        keys = list(members)
        out["ci95_topics"] = boot(
            lambda: np.concatenate(
                [members[keys[k]] for k in rng.integers(0, len(keys), len(keys))]
            )
        )
    return out


def free():
    gc.collect()
    torch.cuda.empty_cache()


bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16)  # fmt: skip

# %% [markdown]
# ## 4. Reference: base model, no fine-tuning
# A freshly initialised classification head is random, so "zero-shot" with it is meaningless. Instead the **base
# Qwen3-1.7B is prompted** (chat template, thinking off) and the next-token logits of "eligible" vs "excluded"
# are compared (one forward pass, no sampling). This runs on the 200-pair subset.

# %%
SYSTEM = ("You decide whether a patient is eligible for a clinical trial, from the patient description and the "
          "trial's inclusion and exclusion criteria. Answer with exactly one word: eligible or excluded.")  # fmt: skip


def fit(text, n=MAX_LEN - 60):
    ids = tok(text, truncation=True, max_length=n)["input_ids"]
    return tok.decode(ids)


def zero_shot(rows, batch=8):
    lm = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={"": 0},
                                              dtype=torch.float16)  # fmt: skip
    lm.eval()
    first = [tok.encode(w, add_special_tokens=False)[0] for w in LABELS]
    assert first[0] != first[1], f"labels share a first token: {first}"
    tok.padding_side = "left"
    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": fit(r["text"])}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]  # fmt: skip
    probs, t0 = [], time.time()
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i : i + batch], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            logits = lm(**enc).logits[:, -1, :].float()
        pair = logits[:, first]
        assert torch.isfinite(pair).all(), "non-finite logits in zero-shot scoring"
        probs += torch.softmax(pair, dim=-1)[:, 1].cpu().tolist()
    tok.padding_side = "right"
    del lm
    free()
    return np.array(probs), time.time() - t0


sub = [r for r in test if (r["topic_id"], r["nct_id"]) in subset_keys]
if SMOKE:
    sub = sub[:16]
y_sub = np.array([r["label"] == "excluded" for r in sub], dtype=int)
p_base, t_base = zero_shot(sub)
base_pred = (p_base > 0.5).astype(int)
base_metrics = metrics(
    y_sub, base_pred, [r["topic_id"] for r in sub], n_boot=500 if SMOKE else 2000
)
base_metrics["predicted_excluded_rate"] = float(base_pred.mean())
print("BASE zero-shot (prompted) on subset:", json.dumps({k: base_metrics[k] for k in
      ("n", "accuracy", "balanced_accuracy", "f1_excluded", "predicted_excluded_rate")}))  # fmt: skip
import csv


def save_preds(name, rows, probs, pred):
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["topic_id", "nct_id", "gold", "pred", "p_excluded"])
        for r, pr, pd_ in zip(rows, probs, pred):
            w.writerow([r["topic_id"], r["nct_id"], r["label"], LABELS[int(pd_)], f"{pr:.5f}"])


save_preds("predictions_subset200_base_zeroshot.csv", sub, p_base, base_pred)

# %% [markdown]
# ## 5. QLoRA training (sequence classification)

# %%
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL, num_labels=2, quantization_config=bnb, device_map={"": 0}, dtype=torch.float16)  # fmt: skip
model.config.pad_token_id = tok.pad_token_id
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                        gradient_checkpointing_kwargs={"use_reentrant": False})  # fmt: skip
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="SEQ_CLS",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])  # fmt: skip
model = get_peft_model(model, lora)
model.print_trainable_parameters()


class DS(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.enc = [tok(r["text"], truncation=True, max_length=MAX_LEN)["input_ids"] for r in rows]
        self.y = [int(r["label"] == "excluded") for r in rows]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {
            "input_ids": self.enc[i],
            "attention_mask": [1] * len(self.enc[i]),
            "labels": self.y[i],
        }


def compute_metrics(ev):
    pred, y = ev.predictions.argmax(-1), ev.label_ids
    m = metrics(y, pred, n_boot=1)
    return {
        "accuracy": m["accuracy"],
        "balanced_accuracy": m["balanced_accuracy"],
        "f1_excluded": m["f1_excluded"],
    }


args = TrainingArguments(
    output_dir="/kaggle/temp/ckpt", num_train_epochs=1, max_steps=50 if SMOKE else -1,
    per_device_train_batch_size=4, gradient_accumulation_steps=4, per_device_eval_batch_size=8,
    learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=3 if SMOKE else 17, weight_decay=0.0,
    fp16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=5, eval_strategy="steps", eval_steps=25 if SMOKE else 100,
    save_strategy="no", report_to="none", seed=SEED, data_seed=SEED, remove_unused_columns=False,
    dataloader_num_workers=2)  # fmt: skip
trainer = Trainer(model=model, args=args, train_dataset=DS(train), eval_dataset=DS(val),
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics)  # fmt: skip
t0 = time.time()
trainer.train()
train_seconds = time.time() - t0
logs = trainer.state.log_history
(OUT / "training_log.json").write_text(json.dumps(logs, indent=1))
losses = [(l["step"], l["loss"]) for l in logs if "loss" in l]
assert losses and all(np.isfinite(v) for _, v in losses), "NaN/inf training loss"
print(f"train time {train_seconds / 60:.1f} min; loss first {losses[0]} -> last {losses[-1]}")
print("val evals:", [(l["step"], round(l["eval_accuracy"], 3), round(l["eval_loss"], 3)) for l in logs if "eval_loss" in l])  # fmt: skip
model.save_pretrained(OUT / "adapter")
tok.save_pretrained(OUT / "adapter")

# %% [markdown]
# ## 6. Test: full 2022 set, the 200-pair subset, latency

# %%
model.eval()
model.config.use_cache = False


def predict(rows, batch=8):
    ds = DS(rows)
    order = sorted(range(len(ds)), key=lambda i: len(ds.enc[i]))
    probs = np.zeros(len(ds))
    coll = DataCollatorWithPadding(tok)
    for s in range(0, len(order), batch):
        idx = order[s : s + batch]
        b = coll([{"input_ids": ds.enc[i], "attention_mask": [1] * len(ds.enc[i])} for i in idx])
        with torch.no_grad():
            logits = model(**{k: v.to("cuda") for k, v in b.items()}).logits.float()
        assert torch.isfinite(logits).all(), "non-finite logits at test time"
        probs[idx] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
    return probs


test_rows = test[:48] if SMOKE else test
t0 = time.time()
p_test = predict(test_rows)
test_seconds = time.time() - t0
assert len(p_test) == len(test_rows)
pred_test = (p_test > 0.5).astype(int)
y_test = np.array([r["label"] == "excluded" for r in test_rows], dtype=int)
test_metrics = metrics(
    y_test, pred_test, [r["topic_id"] for r in test_rows], n_boot=500 if SMOKE else 2000
)
test_metrics["predicted_excluded_rate"] = float(pred_test.mean())
print("FINE-TUNED, full 2022 test:", json.dumps({k: test_metrics[k] for k in
      ("n", "accuracy", "balanced_accuracy", "f1_excluded", "predicted_excluded_rate")}))  # fmt: skip
save_preds("predictions_test_2022_finetuned.csv", test_rows, p_test, pred_test)

# subset: batch-size-1 pass (also the latency measurement)
lat, p_sub = [], []
ds_sub = DS(sub)
coll = DataCollatorWithPadding(tok)
for i in range(len(sub)):
    b = coll([{"input_ids": ds_sub.enc[i], "attention_mask": [1] * len(ds_sub.enc[i])}])
    b = {k: v.to("cuda") for k, v in b.items()}
    torch.cuda.synchronize()
    t = time.perf_counter()
    with torch.no_grad():
        logits = model(**b).logits.float()
    torch.cuda.synchronize()
    lat.append(time.perf_counter() - t)
    p_sub.append(torch.softmax(logits, -1)[0, 1].item())
p_sub = np.array(p_sub)
sub_pred = (p_sub > 0.5).astype(int)
ft_metrics = metrics(y_sub, sub_pred, [r["topic_id"] for r in sub], n_boot=500 if SMOKE else 2000)
ft_metrics["predicted_excluded_rate"] = float(sub_pred.mean())
print("FINE-TUNED, 200-pair subset:", json.dumps({k: ft_metrics[k] for k in
      ("n", "accuracy", "balanced_accuracy", "f1_excluded", "predicted_excluded_rate")}))  # fmt: skip
save_preds("predictions_subset200_finetuned.csv", sub, p_sub, sub_pred)

# %%
lat_ms = np.array(lat[1:]) * 1000  # first call includes CUDA warm-up
summary = {
    "smoke": SMOKE, "model": MODEL, "gpu": GPU, "seed": SEED, "max_len": MAX_LEN,
    "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    "lora": {"r": 16, "alpha": 32, "dropout": 0.05, "lr": 2e-4, "effective_batch": 16, "epochs": 1},
    "n_train": len(train), "n_val": len(val), "train_seconds": train_seconds,
    "train_steps": trainer.state.global_step,
    "loss_first_last": [losses[0], losses[-1]],
    "val_evals": [{k: v for k, v in l.items()} for l in logs if "eval_loss" in l],
    "base_zeroshot_prompted_subset200": base_metrics,
    "base_zeroshot_note": "base model PROMPTED (next-token logits eligible vs excluded), not a classification head",
    "finetuned_subset200": ft_metrics,
    "finetuned_test2022_full": test_metrics,
    "test_batched_seconds": test_seconds, "test_batched_pairs_per_sec": len(test_rows) / test_seconds,
    "latency_ms_per_pair_batch1": {"mean": float(lat_ms.mean()), "median": float(np.median(lat_ms)),
                                   "p95": float(np.percentile(lat_ms, 95)), "n": int(len(lat_ms))},
}  # fmt: skip
(OUT / "metrics.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: summary[k] for k in ("gpu", "train_seconds", "train_steps", "loss_first_last",
      "latency_ms_per_pair_batch1", "test_batched_pairs_per_sec")}, indent=1))  # fmt: skip
print("outputs:", sorted(p.name for p in OUT.iterdir()))
