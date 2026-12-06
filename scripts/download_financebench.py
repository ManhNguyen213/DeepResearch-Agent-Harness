"""Download PatronusAI/financebench JSONL files and selected multi-year SEC 10-K PDFs.

Data Flow:
    GitHub ``patronus-ai/financebench`` -> ``data/raw/financebench/*.jsonl`` +
    ``data/raw/financebench/pdfs/<doc_name>.pdf`` for multi-year corporate chains.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import truststore

truststore.inject_into_ssl()

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data/raw/financebench"
PDF_DIR = RAW_DIR / "pdfs"

DATA_BASE = "https://raw.githubusercontent.com/patronus-ai/financebench/main/data"
PDF_BASE = "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs"

# Representative multi-year SEC 10-K / 10-Q filings to extract real distractor & statement pages
SELECTED_PDF_DOCS = [
    "3M_2018_10K",
    "3M_2022_10K",
    "ADOBE_2017_10K",
    "ADOBE_2022_10K",
    "AMD_2015_10K",
    "AMD_2022_10K",
    "AMCOR_2020_10K",
    "AMCOR_2023_10K",
    "BOEING_2018_10K",
    "BOEING_2022_10K",
    "CORNING_2020_10K",
    "CORNING_2022_10K",
    "LOCKHEEDMARTIN_2021_10K",
    "LOCKHEEDMARTIN_2022_10K",
    "PEPSICO_2021_10K",
    "PEPSICO_2022_10K",
    "VERIZON_2021_10K",
    "VERIZON_2022_10K",
    "WALMART_2018_10K",
    "WALMART_2020_10K",
]


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    with httpx.Client(follow_redirects=True, timeout=90.0) as client:
        for fname in ("financebench_open_source.jsonl", "financebench_document_information.jsonl"):
            dest = RAW_DIR / fname
            if not dest.exists() or dest.stat().st_size == 0:
                resp = client.get(f"{DATA_BASE}/{fname}")
                resp.raise_for_status()
                dest.write_bytes(resp.content)
            print(f"Ready JSONL: {fname} ({dest.stat().st_size // 1024} KB)", flush=True)

        downloaded = 0
        for doc_name in SELECTED_PDF_DOCS:
            pdf_path = PDF_DIR / f"{doc_name}.pdf"
            if pdf_path.exists() and pdf_path.stat().st_size > 10_000:
                downloaded += 1
                continue
            url = f"{PDF_BASE}/{doc_name}.pdf"
            resp = client.get(url)
            if resp.status_code == 200 and len(resp.content) > 10_000:
                pdf_path.write_bytes(resp.content)
                downloaded += 1
                print(
                    f"  Downloaded {doc_name}.pdf ({len(resp.content) // 1024} KB)",
                    flush=True,
                )
            else:
                print(f"  Skipped {doc_name}.pdf (status={resp.status_code})", flush=True)

    print(f"Total SEC 10-K PDFs ready in {PDF_DIR}: {downloaded}", flush=True)


if __name__ == "__main__":
    main()
