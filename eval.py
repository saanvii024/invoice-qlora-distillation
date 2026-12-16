import re
from collections import Counter
from pydantic import ValidationError
from tqdm import tqdm
import torch
from schema import Receipt

SCALARS = ("total", "subtotal", "tax", "discount")

def _norm_item(it) -> tuple[str, float, float]:
    name = re.sub(r"[^a-z0-9]+", " ", it.name.lower()).strip()
    return (name, round(float(it.qty), 2), round(float(it.price), 2))

def score_predictions(preds: list[str], golds: list[str]) -> dict:
    stats = {k: {"tp": 0, "fp": 0, "fn": 0} for k in (*SCALARS, "items")}
    valid = 0

    for pred_raw, gold_raw in zip(preds, golds):
        gold = Receipt.model_validate_json(gold_raw)
        try:
            pred = Receipt.model_validate_json(pred_raw.strip())
            valid += 1
        except ValidationError:
            # invalid json: every non-null gold field and item is a miss
            for k in SCALARS:
                if getattr(gold, k) is not None:
                    stats[k]["fn"] += 1
            stats["items"]["fn"] += len(gold.items)
            continue

        for k in SCALARS:
            g, p = getattr(gold, k), getattr(pred, k)
            if g is None and p is None:
                continue
            elif g is not None and p is not None and abs(g - p) <= 0.01:
                stats[k]["tp"] += 1
            else:
                if p is not None:
                    stats[k]["fp"] += 1
                if g is not None:
                    stats[k]["fn"] += 1

        g_items = Counter(_norm_item(i) for i in gold.items)
        p_items = Counter(_norm_item(i) for i in pred.items)
        tp = sum((g_items & p_items).values())
        stats["items"]["tp"] += tp
        stats["items"]["fp"] += sum(p_items.values()) - tp
        stats["items"]["fn"] += sum(g_items.values()) - tp

    f1_by_field = {}
    for k, c in stats.items():
        denom = 2 * c["tp"] + c["fp"] + c["fn"]
        if denom > 0:
            f1_by_field[k] = round(2 * c["tp"] / denom * 100, 2)

    macro_f1 = round(sum(f1_by_field.values()) / max(len(f1_by_field), 1), 2)
    validity = round(valid / max(len(golds), 1) * 100, 2)
    return {"strict_validity": validity, "macro_f1": macro_f1, "per_field_f1": f1_by_field}

@torch.inference_mode()
def evaluate_model(model, tokenizer, rows: list[dict], max_new_tokens: int = 512) -> dict:
    preds, golds = [], []
    for row in tqdm(rows, desc="eval"):
        prompt_msgs = row["messages"][:2]
        prompt = tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen = out[0][inputs["input_ids"].shape[1] :]
        preds.append(tokenizer.decode(gen, skip_special_tokens=True))
        golds.append(row["messages"][2]["content"])
    return score_predictions(preds, golds)