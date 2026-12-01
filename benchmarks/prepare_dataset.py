import json
import urllib.request
import os


def prepare_qqp_1000():
    print("==================================================================")
    print("   FETCHING UNFILTERED 1,000 QUORA QUESTION PAIRS (500 + 500)     ")
    print("==================================================================")

    url = "https://huggingface.co/datasets/SetFit/qqp/resolve/main/train.jsonl"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    target_duplicates = 500
    target_non_duplicates = 500

    pairs = []
    dup_count = 0
    non_dup_count = 0

    print(f"Streaming unfiltered pairs from: {url}")
    with urllib.request.urlopen(req) as resp:
        for line in resp:
            data = json.loads(line.decode("utf-8"))
            label = int(data["label"])
            q1 = data["text1"].strip()
            q2 = data["text2"].strip()

            if not q1 or not q2:
                continue

            if label == 1 and dup_count < target_duplicates:
                pairs.append(
                    {
                        "id": len(pairs) + 1,
                        "qqp_idx": data.get("idx"),
                        "q1": q1,
                        "q2": q2,
                        "is_duplicate": 1,
                        "answer": f"Answer for QQP #{data.get('idx')}: {q1[:60]}",
                    }
                )
                dup_count += 1
            elif label == 0 and non_dup_count < target_non_duplicates:
                pairs.append(
                    {
                        "id": len(pairs) + 1,
                        "qqp_idx": data.get("idx"),
                        "q1": q1,
                        "q2": q2,
                        "is_duplicate": 0,
                        "answer": f"Answer for QQP #{data.get('idx')}: {q1[:60]}",
                    }
                )
                non_dup_count += 1

            if dup_count >= target_duplicates and non_dup_count >= target_non_duplicates:
                break

    print(
        f"Collected {len(pairs)} unfiltered pairs: {dup_count} duplicates (label=1), {non_dup_count} non-duplicates (label=0)."
    )

    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)
    dataset_path = os.path.join(data_dir, "qqp_1000.json")
    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, indent=2)
    print(f"Saved unfiltered dataset to {dataset_path}")


if __name__ == "__main__":
    prepare_qqp_1000()
