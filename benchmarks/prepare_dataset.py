import json
import os
import random
import urllib.request


def prepare_qqp_1000(random_state: int = 42):
    print("==================================================================")
    print(" RANDOM UNFILTERED SAMPLING: 1,000 QQP PAIRS (random_state=42)    ")
    print("==================================================================")

    url = "https://huggingface.co/datasets/SetFit/qqp/resolve/main/train.jsonl"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    target_duplicates = 500
    target_non_duplicates = 500

    rng = random.Random(random_state)
    dup_reservoir = []
    non_dup_reservoir = []
    dup_seen = 0
    non_dup_seen = 0

    print(f"Streaming entire dataset for reservoir sampling (seed={random_state}): {url}")
    with urllib.request.urlopen(req) as resp:
        for line in resp:
            data = json.loads(line.decode("utf-8"))
            label = int(data["label"])
            q1 = data["text1"].strip()
            q2 = data["text2"].strip()

            if not q1 or not q2:
                continue

            record = {
                "qqp_idx": data.get("idx"),
                "q1": q1,
                "q2": q2,
                "is_duplicate": label,
                "answer": f"Answer for QQP #{data.get('idx')}: {q1[:60]}",
            }

            if label == 1:
                dup_seen += 1
                if len(dup_reservoir) < target_duplicates:
                    dup_reservoir.append(record)
                else:
                    j = rng.randrange(dup_seen)
                    if j < target_duplicates:
                        dup_reservoir[j] = record
            elif label == 0:
                non_dup_seen += 1
                if len(non_dup_reservoir) < target_non_duplicates:
                    non_dup_reservoir.append(record)
                else:
                    j = rng.randrange(non_dup_seen)
                    if j < target_non_duplicates:
                        non_dup_reservoir[j] = record

    # Combine and shuffle deterministically with the same seed
    combined = dup_reservoir + non_dup_reservoir
    rng.shuffle(combined)

    pairs = []
    for i, item in enumerate(combined, start=1):
        pairs.append({"id": i, **item})

    print(
        f"Scanned {dup_seen} duplicate rows and {non_dup_seen} non-duplicate rows."
    )
    print(
        f"Sampled {len(pairs)} unfiltered pairs (random_state={random_state}): "
        f"{len(dup_reservoir)} duplicates (label=1), {len(non_dup_reservoir)} non-duplicates (label=0)."
    )

    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)
    dataset_path = os.path.join(data_dir, "qqp_1000.json")
    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, indent=2)
    print(f"Saved randomly sampled dataset to {dataset_path}")


if __name__ == "__main__":
    prepare_qqp_1000(random_state=42)
