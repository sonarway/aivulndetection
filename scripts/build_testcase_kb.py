from __future__ import annotations
import re
import json
from pathlib import Path

TESTCASES_DIR = Path("/Users/aliia.abliazova/ai-use-cases/testcases")
OUT_DIR = Path("/Users/aliia.abliazova/ai-use-cases/data/testcase_kb")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSONL = OUT_DIR / "kb.jsonl"

# only .c files
FILE_EXT = ".c"

# classify as good/bad based on filename or code
GOOD_PAT = re.compile(r"good", re.IGNORECASE)
BAD_PAT = re.compile(r"bad", re.IGNORECASE)

# extract CWE id from folder name (CWE690 or CWE-690)
CWE_PAT = re.compile(r"(CWE-?\d+)")


def normalize_cwe(folder: str) -> str | None:
    m = CWE_PAT.search(folder)
    if not m:
        return None
    cwe = m.group(1)
    if not cwe.startswith("CWE-"):
        cwe = "CWE-" + cwe.replace("CWE", "")
    return cwe


def classify_label(filename: str, code: str) -> str | None:
    # Juliet: function names contain good/bad
    if re.search(r"\bvoid\s+\w*bad\w*\s*\(", code, re.IGNORECASE):
        return "bad"
    if re.search(r"\bvoid\s+\w*good\w*\s*\(", code, re.IGNORECASE):
        return "good"
    # fallback to filename
    if BAD_PAT.search(filename):
        return "bad"
    if GOOD_PAT.search(filename):
        return "good"
    return None


def main():
    rows = 0
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for folder in TESTCASES_DIR.iterdir():
            if not folder.is_dir():
                continue
            cwe_id = normalize_cwe(folder.name)
            if not cwe_id:
                continue
            for path in folder.rglob(f"*{FILE_EXT}"):
                try:
                    code = path.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                label = classify_label(path.name, code)
                if label is None:
                    continue
                rec = {
                    "cwe_id": cwe_id,
                    "label": label,
                    "source": str(path),
                    "code": code,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rows += 1

    print(f"Wrote {rows} records to {OUT_JSONL}")


if __name__ == "__main__":
    main()
