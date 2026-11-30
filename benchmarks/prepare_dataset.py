import json
import urllib.request
import time
import os
import numpy as np
from fastembed import TextEmbedding

def prepare_qqp_1000():
    print("==================================================================")
    print("      FETCHING 1,000 AUTHENTIC QUORA QUESTION PAIRS (QQP)        ")
    print("==================================================================")
    
    url = "https://huggingface.co/datasets/SetFit/qqp/resolve/main/train.jsonl"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    
    pairs = []
    target_duplicates = 500
    target_non_duplicates = 500
    
    dup_count = 0
    non_dup_count = 0
    total_needed = target_duplicates + target_non_duplicates
    
    print(f"Connecting to Hugging Face dataset stream: {url}")
    with urllib.request.urlopen(req) as resp:
        for line in resp:
            data = json.loads(line.decode("utf-8"))
            label = int(data["label"])
            q1 = data["text1"].strip()
            q2 = data["text2"].strip()
            
            # Skip empty or identical strings
            if not q1 or not q2 or q1.lower() == q2.lower():
                continue
                
            if label == 1 and dup_count < target_duplicates:
                pairs.append({
                    "id": len(pairs) + 1,
                    "q1": q1,
                    "q2": q2,
                    "is_duplicate": 1,
                    "answer": f"Verified answer for: {q1[:60]}..."
                })
                dup_count += 1
            elif label == 0 and non_dup_count < target_non_duplicates:
                pairs.append({
                    "id": len(pairs) + 1,
                    "q1": q1,
                    "q2": q2,
                    "is_duplicate": 0,
                    "answer": f"Verified answer for: {q1[:60]}..."
                })
                non_dup_count += 1
                
            if dup_count >= target_duplicates and non_dup_count >= target_non_duplicates:
                break
                
    print(f"Collected {len(pairs)} authentic QQP pairs: {dup_count} duplicates (1), {non_dup_count} non-duplicates (0).")
    
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)
    dataset_path = os.path.join(data_dir, "qqp_1000.json")
    
    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, indent=2)
    print(f"Saved dataset to {dataset_path}")
    
    # Now generate real embeddings using all-MiniLM-L6-v2
    print("\nInitializing real all-MiniLM-L6-v2 model for embedding generation...")
    model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Collect all unique queries
    unique_queries = list(set([p["q1"] for p in pairs] + [p["q2"] for p in pairs]))
    print(f"Generating real 384-dimensional embeddings for {len(unique_queries)} unique queries...")
    
    start_time = time.time()
    embeddings = list(model.embed(unique_queries, batch_size=64))
    elapsed = time.time() - start_time
    print(f"Completed {len(unique_queries)} embeddings in {elapsed:.2f}s ({len(unique_queries)/elapsed:.1f} queries/sec).")
    
    # Create query -> vector lookup dictionary (normalized for cosine similarity)
    embedding_dict = {}
    for q, emb in zip(unique_queries, embeddings):
        # Normalize to unit length
        norm = np.linalg.norm(emb)
        unit_vec = (emb / norm).tolist() if norm > 0 else emb.tolist()
        embedding_dict[q.lower().strip()] = [round(float(v), 6) for v in unit_vec]
        
    embeddings_path = os.path.join(data_dir, "qqp_embeddings_1000.json")
    with open(embeddings_path, "w", encoding="utf-8") as f:
        json.dump(embedding_dict, f)
    print(f"Saved embedding dictionary to {embeddings_path}")
    print("Real all-MiniLM-L6-v2 dataset preparation complete!\n")

if __name__ == "__main__":
    prepare_qqp_1000()
