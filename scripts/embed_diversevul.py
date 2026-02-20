from __future__ import annotations
import json
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import torch

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
from transformers import AutoTokenizer, AutoModel

DATA_DIR = Path("/Users/aliia.abliazova/ai-use-cases/data/diversevul_664")
OUT_DIR = Path("/Users/aliia.abliazova/ai-use-cases/data/diversevul_664/embeddings")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EMBED_MODEL = "microsoft/codebert-base"
BATCH_SIZE = 64
MAX_LEN = 128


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
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        out = model(**enc)
        vecs = mean_pool(out.last_hidden_state, enc["attention_mask"]).cpu().numpy()
        all_vecs.append(vecs)
    return np.vstack(all_vecs)


def embed_split(split: str, data_dir: Path):
    path = data_dir / f"{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"Missing {path}")

    records = load_jsonl(path)
    texts = [r["code"] for r in records]
    ids = [r["id"] for r in records]

    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    model = AutoModel.from_pretrained(EMBED_MODEL).to(DEVICE)
    model.eval()

    embeddings = embed_texts(texts, tokenizer, model)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.clip(norms, 1e-9, None)

    np.save(OUT_DIR / f"{split}_embeddings.npy", embeddings)
    with (OUT_DIR / f"{split}_ids.json").open("w", encoding="utf-8") as f:
        json.dump(ids, f)

    print(f"Saved {split} embeddings: {embeddings.shape}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train","val","test","all"], default="all")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    splits = ["train","val","test"] if args.split == "all" else [args.split]
    for split in splits:
        embed_split(split, data_dir)


if __name__ == "__main__":
    main()
