"""What would it cost to send every document, whole, to a large model? One model, one estimate, in tokens.

  python estimate_cost.py

Tokens are counted with the small model's tokenizer (a proxy for the large model's own count). The text this code extracts stops at
40 PDF pages, so a whole PDF is estimated as its page count times the average tokens per page measured on the PDFs of 40 pages
or fewer, and the average is over PDFs only; with no PDFs, documents count as the tokens of their extracted text. Priced: one request per document, about 500 tokens of instructions, 20 tokens of answer, at the list price of a mid-priced
model, $2 per million tokens in and $10 out, at 1.0855 dollars per euro; no batch discount or caching. The prices were read from the
provider's page on 2026-12-10 and must be checked before use. Writes results/cost.json.
"""
import json
import statistics as st

from common import RESULTS, load_documents


def doubtful_share():
    """The share of documents the student marks doubtful (from run_experiments.py), or None if it has not been run."""
    path = RESULTS / "pieces16" / "summary.json"
    if not path.exists():
        return None
    flag = json.loads(path.read_text(encoding="utf-8"))["flag"]
    return flag["new" if "new" in flag else "development"]["share_sent_on"]

USD_PER_MILLION_IN, USD_PER_MILLION_OUT = 2.0, 10.0
USD_PER_EUR = 1.0855
INSTRUCTION_TOKENS, ANSWER_TOKENS = 500, 20
MODEL = "intfloat/multilingual-e5-small"


def main():
    from pypdf import PdfReader
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = []  # (pages or None, tokens of the extracted text)
    for d in load_documents():
        pages = None
        if d.path.suffix.lower() == ".pdf":
            try:
                pages = len(PdfReader(d.path).pages)
            except Exception:
                pass
        rows.append((pages, len(tok(d.text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"])))
    short = [r for r in rows if r[0] and r[0] <= 40]
    tokens_per_page = sum(t for _, t in short) / sum(p for p, _ in short) if short else None
    # PDFs are priced by pages x tokens per page and the average is taken over PDFs only (other files would pull it down); with no PDFs
    # at all, every document is priced by the tokens of its extracted text
    pdf_pages = [p for p, _ in rows if p]
    tokens_whole = st.mean(p * tokens_per_page for p in pdf_pages) if (pdf_pages and tokens_per_page) else st.mean(t for _, t in rows)
    share = doubtful_share()
    tokens_in = tokens_whole + INSTRUCTION_TOKENS
    per_1000 = (tokens_in * USD_PER_MILLION_IN + ANSWER_TOKENS * USD_PER_MILLION_OUT) / 1e6 * 1000 / USD_PER_EUR
    out = {"documents_measured": len(rows), "mean_pages": st.mean(pdf_pages) if pdf_pages else None, "tokens_per_page": tokens_per_page,
           "tokens_per_document": tokens_whole, "tokens_in_with_instructions": tokens_in, "eur_per_1000_documents": per_1000,
           "eur_per_100000_documents": 100 * per_1000, "doubtful_share": share, "eur_per_1000_if_only_the_doubtful_share_is_sent": None if share is None else share * per_1000,
           "assumptions": {"usd_per_million_in": USD_PER_MILLION_IN, "usd_per_million_out": USD_PER_MILLION_OUT,
                           "usd_per_eur": USD_PER_EUR, "instruction_tokens": INSTRUCTION_TOKENS, "answer_tokens": ANSWER_TOKENS,
                           "tokenizer": MODEL}}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "cost.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{len(rows)} documents ({len(pdf_pages)} PDFs); average over {"PDFs" if pdf_pages and tokens_per_page else "all documents"}: {tokens_whole:,.0f} tokens per document"
          + (f"; PDFs average {out['mean_pages']:.0f} pages at {tokens_per_page:.0f} tokens per page" if tokens_per_page else ""))
    print(f"one request per document ({tokens_in:,.0f} tokens in with instructions): EUR {per_1000:.2f} per 1,000 documents, "
          f"EUR {100 * per_1000:,.0f} per 100,000")
    if share is not None:
        print(f"EUR {share * per_1000:.2f} per 1,000 if only the doubtful {100 * share:.0f}% went to the large model")


if __name__ == "__main__":
    main()
