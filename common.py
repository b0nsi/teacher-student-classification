"""Shared helpers: document list, text extraction, language guess, folds, intervals."""
import csv
import hashlib
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("TSC_DATA", HERE / "data"))   # your documents.csv and labels.csv
WORK = Path(os.environ.get("TSC_WORK", HERE / "work"))
DOCUMENTS = Path(os.environ.get("TSC_DOCUMENTS", HERE / "documents"))
RESULTS = Path(os.environ.get("TSC_RESULTS", HERE / "results"))
FIGURES = Path(os.environ.get("TSC_FIGURES", HERE / "figures"))
SEED = 7

CATEGORIES = ["Money", "Jobs and workplace", "Health and safety", "Computing",
              "Public administration and services", "Knowledge and culture"]
ADMIN = "Public administration and services"

# (name, what goes in it, example): the written definitions the large model was given.
DEFINITIONS = [
    ("Money", "budgets, tax, accounts, official economic figures", "municipal budget, tax form, public finance tables"),
    ("Jobs and workplace", "hiring, employment, careers, working arrangements, the labour market",
     "CV guide, flexible working request, job vacancies"),
    ("Health and safety", "staying healthy and avoiding harm", "cold weather leaflet, electrical safety checklist"),
    ("Computing", "software, networks, data formats, computer methods", "internet standard, programming article, machine learning paper"),
    (ADMIN, "how public bodies run and the services they provide", "board minutes, passenger rights, school services"),
    ("Knowledge and culture", "science, history, arts, literature", "photosynthesis, Dante, a novel"),
]

# Hand-written word lists (English and Italian) for the keyword baseline.
KEYWORDS = {
    "Money": "budget tax invoice payment bank revenue expenditure accounts finance bilancio imposta fattura pagamento spesa entrate",
    "Jobs and workplace": "job vacancy recruitment employment career applicant salary curriculum lavoro concorso assunzione "
                          "occupazione candidatura impiego",
    "Health and safety": "health safety hazard fire injury illness cold heat salute sicurezza rischio incendio malattia farmacia",
    "Computing": "protocol software server computer network algorithm data format programmazione informatico rete sistema",
    ADMIN: "government public council board minutes policy services regulation school comune "
           "amministrazione regolamento servizi delibera consiglio",
    "Knowledge and culture": "history science theory art music novel century theorem storia scienza arte secolo romanzo teoria",
}


@dataclass
class Doc:
    id: str
    path: Path
    part: str          # "development" (cross-validated) or "new" (scored once, trained on all the development documents)
    family: str        # documents from one source never sit in both training and test
    text: str
    label: str         # the label you obtained from your large model


def _read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def clean(text: str) -> str:
    text = text.replace("\x00", " ")
    return re.sub(r"[ \t\r\f\v]+", " ", re.sub(r"\n\s*\n+", "\n", text)).strip()


def extract_text(path: Path) -> str:
    """Best-effort plain text; empty when the file cannot be read."""
    ext = path.suffix.lower().lstrip(".")
    try:
        if ext in ("txt", "html", "csv"):
            return clean(path.read_text(encoding="utf-8", errors="replace"))
        if ext == "pdf":
            from pypdf import PdfReader
            return clean("\n".join((p.extract_text() or "") for p in PdfReader(path).pages[:40]))
        if ext == "docx":
            import docx
            d = docx.Document(str(path))
            parts = [p.text for p in d.paragraphs]
            parts += [" | ".join(c.text for c in row.cells) for t in d.tables for row in t.rows]
            return clean("\n".join(parts))
        if ext == "xlsx":
            import openpyxl
            parts = []
            for ws in openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[:6]:
                parts.append(f"[sheet {ws.title}]")
                for i, row in enumerate(ws.iter_rows(values_only=True)):
                    if i >= 80:
                        break
                    parts.append(" | ".join("" if v is None else str(v) for v in row))
            return clean("\n".join(parts))
        if ext == "pptx":
            from pptx import Presentation
            parts = []
            for i, slide in enumerate(Presentation(str(path)).slides, 1):
                parts.append(f"[slide {i}]")
                parts += [s.text_frame.text for s in slide.shapes if s.has_text_frame]
            return clean("\n".join(parts))
    except Exception as e:
        print(f"  could not read {path.name}: {type(e).__name__}")
    return ""


def cached_text(path: Path, sha: str) -> str:
    cache = WORK / "text" / f"{sha}.txt"
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    text = extract_text(path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(text, encoding="utf-8", errors="replace")
    return text


def load_documents() -> list:
    """Your documents with their text and labels, development documents first, then any "new" ones.

    data/documents.csv   id, file, family   and optionally  part  (development or new; empty means development)
    data/labels.csv      id, label          one of the six category names in CATEGORIES
    `file` is relative to the documents folder (TSC_DOCUMENTS, default ./documents). `family` names the source: documents with the
    same family are never split between training and test (leave it empty to treat every document as its own family).
    """
    for name in ("documents.csv", "labels.csv"):
        if not (DATA / name).exists():
            raise SystemExit(f"{DATA / name} is missing. Copy data/{name.replace('.csv', '.template.csv')} to data/{name} and fill it in "
                             "(see the README), or run make_demo.py for a synthetic example.")
    labels = {r["id"]: r["label"].strip() for r in _read_csv(DATA / "labels.csv")}
    rows = _read_csv(DATA / "documents.csv")
    problems = [f"{r['id']}: no label" for r in rows if r["id"] not in labels]
    problems += [f"{i}: unknown category '{lab}'" for i, lab in labels.items() if lab not in CATEGORIES]
    problems += [f"{r['id']}: file {DOCUMENTS / r['file']} not found" for r in rows if not (DOCUMENTS / r["file"]).exists()]
    problems += [f"{r['id']}: part must be 'development' or 'new'" for r in rows if (r.get("part") or "development") not in ("development", "new")]
    if problems:
        raise SystemExit("Problems in your data files:\n  " + "\n  ".join(problems[:20]) + (f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else ""))
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("documents.csv has duplicate ids")
    docs = []
    for r in rows:
        path = DOCUMENTS / r["file"]
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        docs.append(Doc(r["id"], path, (r.get("part") or "development").strip(), (r.get("family") or r["id"]).strip(),
                        cached_text(path, sha), labels[r["id"]]))
    docs.sort(key=lambda d: d.part == "new")  # stable: development first, then new
    if len(CATEGORIES) > len({d.label for d in docs}):
        print("note: some of the six categories have no documents in your labels")
    return docs


def n_development(docs) -> int:
    """How many leading documents are development documents."""
    return sum(d.part == "development" for d in docs)


# ---- text pieces and language ----------------------------------------------------------------------------------------

PIECE_CHARS, MAX_PIECES = 1000, 16


def spread(text: str, cap: int = MAX_PIECES) -> list:
    """Up to `cap` pieces of 1,000 characters spread evenly from the start to the end of the text."""
    pieces = [text[i:i + PIECE_CHARS] for i in range(0, len(text), PIECE_CHARS)]
    if len(pieces) <= cap:
        return pieces
    return [pieces[round(i * (len(pieces) - 1) / (cap - 1))] for i in range(cap)]


ITALIAN_WORDS = """il lo la i gli le un uno una di del dello della dei degli delle a al allo alla ai agli alle da dal dallo dalla dai dagli dalle
in nel nello nella nei negli nelle su sul sullo sulla sui sugli sulle con per tra fra e ed o od ma se che chi cui non più meno come anche
sono è sia essere stato stata stati state viene vengono può possono deve devono ha hanno avere questo questa questi queste quello quella
quelli quelle suo sua suoi sue loro ogni tutti tutte tutto tutta altro altra altri altre dove quando mentre quindi inoltre nonché presso
secondo parte anno anni art""".split()


def detect_language(text: str) -> str:
    """'en', 'it' or 'other', from common words that belong to only one of the two languages."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    own = {"en": set(ENGLISH_STOP_WORDS) - set(ITALIAN_WORDS), "it": set(ITALIAN_WORDS) - set(ENGLISH_STOP_WORDS)}
    words = re.findall(r"[^\W\d_]+", text[:20000].lower())
    counts = {lang: sum(w in ws for w in words) for lang, ws in own.items()}
    best = max(counts, key=counts.get)
    return best if words and counts[best] / len(words) >= 0.05 else "other"


# ---- folds and intervals ---------------------------------------------------------------------------------------------

def grouped_folds(docs, k: int = 5, repeats: int = 1, seed: int = SEED):
    """Repeated k-fold in which every source family goes to one fold. Returns (train indices, test indices) pairs."""
    members = {}
    for i, d in enumerate(docs):
        members.setdefault(d.family, []).append(i)
    n_folds = min(k, len(members))
    folds = []
    for r in range(repeats):
        rng = random.Random(seed * 1000 + r)
        families = sorted(members)
        rng.shuffle(families)
        families.sort(key=lambda f: -len(members[f]))
        bins = [[] for _ in range(n_folds)]
        order = list(range(n_folds))
        rng.shuffle(order)
        for family in families:
            bins[min(order, key=lambda b: len(bins[b]))].extend(members[family])
        for test in bins:
            held = set(test)
            folds.append(([i for i in range(len(docs)) if i not in held], sorted(test)))
    return folds


def wilson(k: int, n: int, z: float = 1.96):
    """95% Wilson interval for k successes in n trials."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half) if k else 0.0), (min(1.0, centre + half) if k < n else 1.0)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
