from __future__ import annotations
import json
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

KB_JSONL = Path("/Users/aliia.abliazova/ai-use-cases/data/testcase_kb/kb.jsonl")
OUT_DIR = Path("/Users/aliia.abliazova/ai-use-cases/data/testcase_kb")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EMBED_MODEL = "microsoft/codebert-base"
BATCH_SIZE = 32
MAX_LEN = 256

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


@torch.no_grad()
def embed_texts(texts: List[str], tokenizer, model) -> np.ndarray:
    all_vecs = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        out = model(**enc)
        vecs = mean_pool(out.last_hidden_state, enc["attention_mask"]).cpu().numpy()
        all_vecs.append(vecs)
    return np.vstack(all_vecs)


def main():
    if not KB_JSONL.exists():
        raise SystemExit(f"Missing {KB_JSONL}")

    rows = load_jsonl(KB_JSONL)
    texts = [r["code"] for r in rows]

    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    model = AutoModel.from_pretrained(EMBED_MODEL).to(DEVICE)
    model.eval()

    embeddings = embed_texts(texts, tokenizer, model)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.clip(norms, 1e-9, None)

    np.save(OUT_DIR / "kb_embeddings.npy", embeddings)
    with (OUT_DIR / "kb_meta.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({
                "cwe_id": r["cwe_id"],
                "label": r["label"],
                "source": r["source"],
            }, ensure_ascii=False) + "\n")

    print(f"Saved embeddings: {OUT_DIR / 'kb_embeddings.npy'}")
    print(f"Saved metadata: {OUT_DIR / 'kb_meta.jsonl'}")


if __name__ == "__main__":
    main()
