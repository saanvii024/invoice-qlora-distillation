import argparse, json, os, time
from collections import defaultdict
from pathlib import Path
from datasets import load_dataset
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError
from pydantic import ValidationError
from tqdm import tqdm
from schema import Receipt, SYSTEM_PROMPT

load_dotenv()

client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1")
MODEL = "openai/gpt-oss-120b"
BATCH_SIZE = 5
SLEEP_SEC = 7.0  # stays under groq free tier 10 rpm / 8k tpm

BATCH_SYS_PROMPT = (
    SYSTEM_PROMPT
    + '\nInput is a JSON array of {"id": int, "text": str} receipts. '
    + 'Return strictly {"results": [{"id": int, "receipt": <Receipt JSON>}]} for every input.'
)

def reconstruct_receipt(gt_str: str) -> str:
    # rebuild ocr lines top-to-bottom, left-to-right from cord-v2 valid_line quads
    gt = json.loads(gt_str)
    rows = defaultdict(list)
    for line in gt.get("valid_line", []):
        for w in line.get("words", []):
            x = min(w["quad"]["x1"], w["quad"]["x4"])
            rows[w.get("row_id", 0)].append((x, w["text"]))
    return "\n".join(" ".join(t for _, t in sorted(ws)) for _, ws in sorted(rows.items())).strip()

def load_done_ids(path: Path) -> set[int]:
    if not path.exists():
        return set()
    with path.open() as f:
        return {json.loads(line)["id"] for line in f if line.strip()}

def call_teacher(batch: list[dict]) -> list[dict]:
    payload = json.dumps(batch, ensure_ascii=False)
    for attempt in range(3):
        try:
            res = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                response_format={"type": "json_object"},
                extra_body={"reasoning_effort": "low"},
                messages=[
                    {"role": "system", "content": BATCH_SYS_PROMPT},
                    {"role": "user", "content": payload},
                ],
            )
            return json.loads(res.choices[0].message.content).get("results", [])
        except RateLimitError as e:
            wait = float(e.response.headers.get("retry-after", 15)) if e.response else 15.0
            if wait > 120:
                raise RuntimeError(f"daily groq quota hit (retry-after={wait}s); rerun later to resume") from e
            time.sleep(wait + 1)
        except (json.JSONDecodeError, KeyError, AttributeError):
            time.sleep(2)
    return []

def distill_split(split_name: str, hf_split, target: int, out_path: Path):
    done = load_done_ids(out_path)
    pending = []
    for idx, row in enumerate(hf_split):
        if len(done) + len(pending) >= target:
            break
        if idx in done:
            continue
        text = reconstruct_receipt(row["ground_truth"])
        if len(text) >= 15:
            pending.append({"id": idx, "text": text})

    kept, dropped = 0, 0
    with out_path.open("a") as f:
        for i in tqdm(range(0, len(pending), BATCH_SIZE), desc=f"{split_name}"):
            batch = pending[i : i + BATCH_SIZE]
            text_by_id = {b["id"]: b["text"] for b in batch}
            results = call_teacher(batch)

            # validate per item so one bad receipt does not discard the whole batch
            for item in results:
                rid = item.get("id")
                if rid not in text_by_id:
                    continue
                try:
                    parsed = Receipt.model_validate(item.get("receipt"))
                except ValidationError:
                    dropped += 1
                    continue
                record = {
                    "id": rid,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": text_by_id[rid]},
                        {"role": "assistant", "content": parsed.model_dump_json()},
                    ],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                kept += 1
            time.sleep(SLEEP_SEC)

    print(f"[{split_name}] already_done={len(done)} | new_kept={kept} | dropped_invalid={dropped}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="test 5 rows per split (3 api calls)")
    args = parser.parse_args()

    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)

    targets = {"train": 5, "validation": 5, "test": 5} if args.smoke else {"train": 300, "validation": 50, "test": 50}
    file_map = {"train": "train.jsonl", "validation": "val.jsonl", "test": "test.jsonl"}

    for split, target in targets.items():
        # stream only the text column from parquet; skips ~2.3gb of receipt images
        hf_split = load_dataset("naver-clova-ix/cord-v2", split=split, streaming=True, columns=["ground_truth"])
        distill_split(split, hf_split, target, out_dir / file_map[split])
if __name__ == "__main__":
    main()