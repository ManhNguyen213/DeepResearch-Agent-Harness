"""Build authentic PatronusAI/financebench SEC 10-K/10-Q/8-K Corpus and Datasets A & B.

Data Flow:
    1. Archives legacy GR1 Wikipedia/synthetic corpus files out of ``data/corpus/``.
    2. Reads ``data/raw/financebench/financebench_open_source.jsonl`` (150 human-annotated SEC QA
       cases) + ``financebench_document_information.jsonl`` + ``data/raw/financebench/pdfs/*.pdf``.
    3. Emits ``data/corpus/financebench_sec_filings.jsonl`` (~800 real SEC 10-K/10-Q/8-K pages:
       all annotated ground-truth pages + real surrounding MD&A, Balance Sheet, Income Statement,
       Cash Flow, and Footnote distractor pages extracted via ``pypdf``), each with deterministic
       ``chunk_id`` and ``published_date``.
    4. Emits ``data/benchmarks/dataset_a_multihop_qa.json`` (50 multi-statement & cross-filing
       financial QA items with exact ``gold_chunk_ids``).
    5. Emits ``data/benchmarks/dataset_b_temporal_chains.json`` (10 multi-session SEC 10-K temporal
       chains / 37 sequential turns across real corporate fiscal years, including a 10-turn
       high-noise analyst chain testing Context Rot Resistance).
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
RAW_FB_DIR = ROOT / "data/raw/financebench"
PDF_DIR = RAW_FB_DIR / "pdfs"
CORPUS_DIR = ROOT / "data/corpus"
ARCHIVE_DIR = ROOT / "data/raw/gr1_archive"
BENCHMARKS_DIR = ROOT / "data/benchmarks"

QA_JSONL = RAW_FB_DIR / "financebench_open_source.jsonl"
DOC_INFO_JSONL = RAW_FB_DIR / "financebench_document_information.jsonl"
OUT_CORPUS = CORPUS_DIR / "financebench_sec_filings.jsonl"


def _slugify_doc(doc_name: str) -> str:
    """Normalize a FinanceBench doc_name into a clean lowercase identifier for ``doc_*`` chunk IDs."""
    return re.sub(r"[^a-z0-9]+", "_", doc_name.lower()).strip("_")


def _chunk_id(doc_name: str, page_num: int) -> str:
    return f"doc_{_slugify_doc(doc_name)}_p{int(page_num):03d}"


def _derive_published_date(doc_name: str, doc_info: dict[str, dict[str, Any]]) -> str:
    """Resolve an ISO YYYY-MM-DD filing period date from FinanceBench doc_name / metadata."""
    # Explicit dated 8-K (e.g. 'AMCOR_2022_8K_dated-2022-07-01')
    m_dated = re.search(r"dated[-_](\d{4}-\d{2}-\d{2})", doc_name, flags=re.IGNORECASE)
    if m_dated:
        return m_dated.group(1)

    m_q = re.search(r"(20\d{2})Q([1-4])", doc_name, flags=re.IGNORECASE)
    if m_q:
        yr, qtr = m_q.group(1), int(m_q.group(2))
        q_end = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}[qtr]
        return f"{yr}-{q_end}"

    info = doc_info.get(doc_name, {})
    period = info.get("doc_period")
    if period and str(period).isdigit():
        return f"{period}-12-31"

    m_yr = re.search(r"(20\d{2})", doc_name)
    if m_yr:
        return f"{m_yr.group(1)}-12-31"
    return "2022-12-31"


def _archive_legacy_corpus() -> None:
    """Move legacy GR1 Wikipedia & synthetic JSONL files out of ``data/corpus/``."""
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    wiki = CORPUS_DIR / "wikipedia_ai_ml.jsonl"
    if wiki.exists():
        shutil.move(str(wiki), str(ARCHIVE_DIR / "wikipedia_ai_ml.jsonl"))
    synth = CORPUS_DIR / "ai_enterprise_temporal_2023_2025.jsonl"
    if synth.exists():
        synth.unlink()


def _ensure_specific_pdf_page(
    doc_name: str,
    page_num: int,
    company: str,
    pub_date: str,
    chunks_by_id: dict[str, dict[str, Any]],
) -> str:
    """Ensure a specific page from a downloaded SEC PDF is present in ``chunks_by_id``."""
    cid = _chunk_id(doc_name, page_num)
    if cid in chunks_by_id:
        return cid
    pdf_path = PDF_DIR / f"{doc_name}.pdf"
    if pdf_path.exists():
        reader = PdfReader(str(pdf_path))
        if 0 <= page_num < len(reader.pages):
            txt = (reader.pages[page_num].extract_text() or "").strip()
            if txt:
                chunks_by_id[cid] = {
                    "chunk_id": cid,
                    "content": f"[{company} | Filing: {doc_name} | Page {page_num}]\n{txt[:3600]}",
                    "document_title": f"{company} - {doc_name}",
                    "published_date": pub_date,
                    "score": 0.0,
                }
    return cid


def _find_pdf_statement_page(
    doc_name: str,
    keywords: tuple[str, ...],
) -> tuple[int, str] | None:
    """Locate a financial statement page inside ``doc_name.pdf`` matching ``keywords``."""
    pdf_path = PDF_DIR / f"{doc_name}.pdf"
    if not pdf_path.exists():
        return None
    reader = PdfReader(str(pdf_path))
    for idx, page in enumerate(reader.pages):
        txt = (page.extract_text() or "").strip()
        low = txt.lower()
        if len(txt) >= 500 and all(k.lower() in low for k in keywords):
            return idx, txt
    return None


def build_financebench_corpus(
    qa_rows: list[dict[str, Any]],
    doc_info: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build ~800 real SEC 10-K/10-Q/8-K chunks from FinanceBench QA pages + 20 multi-year PDFs."""
    chunks_by_id: dict[str, dict[str, Any]] = {}
    company_by_doc: dict[str, str] = {
        d["doc_name"]: d["company"] for d in doc_info.values() if d.get("doc_name")
    }
    for row in qa_rows:
        company_by_doc.setdefault(row["doc_name"], row["company"])

    # 1. Ingest all ground-truth evidence full pages from FinanceBench (150 QAs)
    for row in qa_rows:
        company = row["company"]
        for ev in row.get("evidence", []):
            dname = ev.get("doc_name") or row["doc_name"]
            pnum = int(ev.get("evidence_page_num") or 0)
            full_text = (ev.get("evidence_text_full_page") or ev.get("evidence_text") or "").strip()
            if not full_text:
                continue
            cid = _chunk_id(dname, pnum)
            pub_date = _derive_published_date(dname, doc_info)
            doc_co = company_by_doc.get(dname, company)
            if cid not in chunks_by_id or len(full_text) > len(chunks_by_id[cid]["content"]):
                chunks_by_id[cid] = {
                    "chunk_id": cid,
                    "content": f"[{doc_co} | Filing: {dname} | Page {pnum}]\n{full_text[:3600]}",
                    "document_title": f"{doc_co} - {dname}",
                    "published_date": pub_date,
                    "score": 0.0,
                }

    # 2. Sample ~32 real substantive pages per downloaded 10-K PDF to create realistic 10-K haystack
    if PDF_DIR.exists():
        for pdf_file in sorted(PDF_DIR.glob("*.pdf")):
            dname = pdf_file.stem
            doc_co = company_by_doc.get(dname, dname.split("_")[0])
            pub_date = _derive_published_date(dname, doc_info)
            reader = PdfReader(str(pdf_file))
            total_pages = len(reader.pages)
            # Prioritize financial statements & MD&A region (pages 15..95) plus evenly spaced pages
            candidate_indices = list(range(15, min(total_pages, 95), 2)) + list(
                range(2, total_pages, max(1, total_pages // 15))
            )
            added_for_pdf = 0
            seen_idx: set[int] = set()
            for p_idx in candidate_indices:
                if p_idx in seen_idx or added_for_pdf >= 32:
                    continue
                seen_idx.add(p_idx)
                cid = _chunk_id(dname, p_idx)
                if cid in chunks_by_id:
                    continue
                txt = (reader.pages[p_idx].extract_text() or "").strip()
                if len(txt) < 650:
                    continue
                chunks_by_id[cid] = {
                    "chunk_id": cid,
                    "content": f"[{doc_co} | Filing: {dname} | Page {p_idx}]\n{txt[:3600]}",
                    "document_title": f"{doc_co} - {dname}",
                    "published_date": pub_date,
                    "score": 0.0,
                }
                added_for_pdf += 1

    return chunks_by_id


def _extract_entities_for_qa(row: dict[str, Any]) -> list[str]:
    ents = [row["company"]]
    m_fy = re.findall(r"\b(?:FY\s*20\d{2}|20\d{2}|Q[1-4]\s*20\d{2})\b", row["question"])
    for tok in m_fy[:2]:
        if tok not in ents:
            ents.append(tok)
    nums = re.findall(r"\$?\d[\d,\.]*%?", row["answer"])
    for n in nums[:2]:
        if len(n) >= 2 and n not in ents:
            ents.append(n)
    return ents


def build_dataset_a(
    qa_rows: list[dict[str, Any]],
    chunks_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build Dataset A: 50 authentic FinanceBench Multi-hop & Cross-Filing Financial QA items."""
    by_fb_id = {r["financebench_id"]: r for r in qa_rows}

    # 1. All 35 multi-page / multi-statement questions directly from FinanceBench
    multi_page_rows = [r for r in qa_rows if len(r.get("evidence", [])) >= 2]
    single_multi_items: list[dict[str, Any]] = []
    for row in multi_page_rows:
        gold_ids = []
        for ev in row["evidence"]:
            dname = ev.get("doc_name") or row["doc_name"]
            cid = _chunk_id(dname, int(ev.get("evidence_page_num") or 0))
            if cid in chunks_by_id and cid not in gold_ids:
                gold_ids.append(cid)
        if gold_ids:
            single_multi_items.append(
                {
                    "id": "",
                    "financebench_id": row["financebench_id"],
                    "question": row["question"],
                    "expected_answer": row["answer"],
                    "entities": _extract_entities_for_qa(row),
                    "gold_chunk_ids": gold_ids,
                    "type": "multi-hop",
                    "difficulty": "hard" if len(gold_ids) >= 2 else "medium",
                }
            )

    # 2. Construct 15 true cross-company / cross-filing financial comparison questions from verified pairs
    cross_pairs = [
        ("financebench_id_00807", "financebench_id_00216", "Compare 3M's quick ratio in Q2 FY2023 against Verizon's quick ratio in FY2022, and state whether either company had a healthy liquidity profile above 1.0."),
        ("financebench_id_03029", "financebench_id_04980", "Compare 3M's FY2018 capital expenditure (in USD millions) with PepsiCo's FY2021 capital expenditure (in USD billions)."),
        ("financebench_id_00499", "financebench_id_00215", "Contrast 3M's FY2022 capital intensity assessment against Verizon's FY2022 capital intensity ratio and assessment."),
        ("financebench_id_03856", "financebench_id_04735", "How did Adobe's operating cash flow ratio change between FY2015 and FY2017 based on its respective Form 10-K filings?"),
        ("financebench_id_00438", "financebench_id_01226", "Compare the FY2022 operating margin trajectory of Adobe against that of 3M, including the key drivers behind 3M's operating margin change."),
        ("financebench_id_06655", "financebench_id_06247", "Compare Amazon's FY2017 days payable outstanding (DPO) against Walmart's FY2018 days payable outstanding (DPO)."),
        ("financebench_id_00799", "financebench_id_00807", "Compare Amcor's quick ratio trend between FY2022 and FY2023 against 3M's quick ratio at Q2 FY2023 close."),
        ("financebench_id_02987", "financebench_id_05915", "Compare Activision Blizzard's FY2019 fixed asset turnover ratio with CVS Health's FY2018 fixed asset turnover ratio."),
        ("financebench_id_00566", "financebench_id_00552", "Compare how Verizon's balance-sheet debt changed between FY2021 and FY2022 versus how Microsoft's balance-sheet debt changed between FY2022 and FY2023."),
        ("financebench_id_02416", "financebench_id_00521", "Contrast Pfizer's major corporate acquisitions reported in its FY2021 10-K against Ulta Beauty's acquisition activity in FY2022 and FY2023."),
        ("financebench_id_03031", "financebench_id_00005", "Compare Lockheed Martin's FY2021 net working capital against Corning's FY2022 working capital position."),
        ("financebench_id_01319", "financebench_id_01328", "Compare the restructuring costs outlined on AES Corporation's FY2022 income statement against PepsiCo's FY2022 income statement restructuring costs."),
        ("financebench_id_00540", "financebench_id_00711", "Compare AES Corporation's FY2022 inventory turnover frequency against Johnson & Johnson's FY2022 inventory turnover."),
        ("financebench_id_07966", "financebench_id_03849", "Compare Activision Blizzard's FY2017-FY2019 3-year average CapEx as a percentage of revenue against MGM Resorts' FY2018-FY2020 3-year average CapEx as a percentage of revenue."),
        ("financebench_id_01079", "financebench_id_00283", "Contrast Amcor's FY2023 acquisition activity and consideration against Pfizer's Q2 2023 expected Upjohn spin-off payment."),
    ]

    cross_items: list[dict[str, Any]] = []
    for id1, id2, custom_q in cross_pairs:
        if id1 not in by_fb_id or id2 not in by_fb_id:
            continue
        r1, r2 = by_fb_id[id1], by_fb_id[id2]
        gids: list[str] = []
        for r in (r1, r2):
            for ev in r.get("evidence", []):
                dname = ev.get("doc_name") or r["doc_name"]
                cid = _chunk_id(dname, int(ev.get("evidence_page_num") or 0))
                if cid in chunks_by_id and cid not in gids:
                    gids.append(cid)
        combined_ans = f"{r1['company']}: {r1['answer'].strip()} | {r2['company']}: {r2['answer'].strip()}"
        ents = list(dict.fromkeys([*_extract_entities_for_qa(r1), *_extract_entities_for_qa(r2)]))
        cross_items.append(
            {
                "id": "",
                "financebench_id": f"{id1}+{id2}",
                "question": custom_q,
                "expected_answer": combined_ans,
                "entities": ents[:6],
                "gold_chunk_ids": gids,
                "type": "cross-doc",
                "difficulty": "hard",
            }
        )

    # Interleave cross-doc and multi-statement items so even top-5 smoke slice covers both types!
    interleaved: list[dict[str, Any]] = []
    i_c, i_m = 0, 0
    while len(interleaved) < 50 and (i_c < len(cross_items) or i_m < len(single_multi_items)):
        if i_c < len(cross_items):
            interleaved.append(cross_items[i_c])
            i_c += 1
        if len(interleaved) < 50 and i_m < len(single_multi_items):
            interleaved.append(single_multi_items[i_m])
            i_m += 1
        if len(interleaved) < 50 and i_m < len(single_multi_items):
            interleaved.append(single_multi_items[i_m])
            i_m += 1

    # Pad from numerical-reasoning FinanceBench items if needed to reach exactly 50
    used_fb = {x["financebench_id"] for x in interleaved}
    for row in qa_rows:
        if len(interleaved) >= 50:
            break
        if row["financebench_id"] in used_fb:
            continue
        gids = [
            _chunk_id(ev.get("doc_name") or row["doc_name"], int(ev.get("evidence_page_num") or 0))
            for ev in row.get("evidence", [])
        ]
        gids = [g for g in gids if g in chunks_by_id]
        if gids:
            interleaved.append(
                {
                    "id": "",
                    "financebench_id": row["financebench_id"],
                    "question": row["question"],
                    "expected_answer": row["answer"],
                    "entities": _extract_entities_for_qa(row),
                    "gold_chunk_ids": gids,
                    "type": "multi-hop",
                    "difficulty": "medium",
                }
            )

    dataset_a = interleaved[:50]
    for idx, item in enumerate(dataset_a, start=1):
        item["id"] = f"fb_mh_{idx:02d}"

    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
    (BENCHMARKS_DIR / "dataset_a_multihop_qa.json").write_text(
        json.dumps(dataset_a, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return dataset_a


def build_dataset_b(
    doc_info: dict[str, dict[str, Any]],
    chunks_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build Dataset B: 10 authentic Multi-session SEC 10-K/10-Q Temporal Chains (37 turns)."""
    # Ensure Verizon 2021 & Boeing 2022 Balance Sheet pages from PDFs are indexed if needed
    vz21_bs = _find_pdf_statement_page(
        "VERIZON_2021_10K", ("consolidated balance sheets", "cash and cash equivalents", "2,921")
    )
    vz21_cid = _chunk_id("VERIZON_2021_10K", vz21_bs[0]) if vz21_bs else _chunk_id("VERIZON_2021_10K", 62)
    if vz21_bs:
        _ensure_specific_pdf_page("VERIZON_2021_10K", vz21_bs[0], "Verizon", "2021-12-31", chunks_by_id)

    ba22_bs = _find_pdf_statement_page(
        "BOEING_2022_10K", ("consolidated statements of financial position", "cash and cash equivalents")
    )
    ba22_bs_cid = _chunk_id("BOEING_2022_10K", ba22_bs[0]) if ba22_bs else _chunk_id("BOEING_2022_10K", 54)
    if ba22_bs:
        _ensure_specific_pdf_page("BOEING_2022_10K", ba22_bs[0], "Boeing", "2022-12-31", chunks_by_id)

    # 9 verified 3-turn multi-year corporate SEC filing chains (100% real audited numbers!)
    nine_specs = [
        {
            "entity": "3M",
            "attribute": "cash_and_cash_equivalents",
            "metric_label": "cash and cash equivalents (in USD millions)",
            "old_period": "FY2018 (December 31, 2018 Form 10-K)",
            "old_val": "2,853",
            "old_cid": _chunk_id("3M_2018_10K", 57),
            "new_val": "4,258",
            "new_cid": _chunk_id("3M_2023Q2_10Q", 4),
            "mid_cid": _chunk_id("3M_2022_10K", 49),
            "latest_hint": "most recent Q2 2023 Form 10-Q Consolidated Balance Sheet",
        },
        {
            "entity": "Walmart",
            "attribute": "total_revenues",
            "metric_label": "total revenues (in USD millions)",
            "old_period": "FY2018 (Form 10-K ended January 31, 2018)",
            "old_val": "500,343",
            "old_cid": _chunk_id("WALMART_2018_10K", 56),
            "new_val": "523,964",
            "new_cid": _chunk_id("WALMART_2020_10K", 50),
            "mid_cid": _chunk_id("WALMART_2019_10K", 47),
            "latest_hint": "most recent Form 10-K Consolidated Statements of Income in the corpus",
        },
        {
            "entity": "PepsiCo",
            "attribute": "net_income",
            "metric_label": "consolidated GAAP net income before noncontrolling interests (in USD millions)",
            "old_period": "FY2021 (Form 10-K ended December 25, 2021)",
            "old_val": "7,679",
            "old_cid": _chunk_id("PEPSICO_2021_10K", 61),
            "new_val": "8,978",
            "new_cid": _chunk_id("PEPSICO_2022_10K", 61),
            "mid_cid": _chunk_id("PEPSICO_2022_10K", 63),
            "latest_hint": "most recent FY2022 Form 10-K Consolidated Statement of Income",
        },
        {
            "entity": "Lockheed_Martin",
            "attribute": "total_net_sales",
            "metric_label": "total net sales (in USD millions)",
            "old_period": "FY2020 (Form 10-K ended December 31, 2020)",
            "old_val": "65,398",
            "old_cid": _chunk_id("LOCKHEEDMARTIN_2020_10K", 66),
            "new_val": "65,984",
            "new_cid": _chunk_id("LOCKHEEDMARTIN_2022_10K", 62),
            "mid_cid": _chunk_id("LOCKHEEDMARTIN_2021_10K", 67),
            "latest_hint": "most recent Form 10-K Consolidated Statements of Earnings",
        },
        {
            "entity": "Corning",
            "attribute": "cash_and_cash_equivalents",
            "metric_label": "cash and cash equivalents at year-end (in USD millions)",
            "old_period": "FY2020 (December 31, 2020 Consolidated Balance Sheet)",
            "old_val": "2,672",
            "old_cid": _chunk_id("CORNING_2020_10K", 71),
            "new_val": "1,671",
            "new_cid": _chunk_id("CORNING_2022_10K", 59),
            "mid_cid": _chunk_id("CORNING_2021_10K", 64),
            "latest_hint": "most recent Form 10-K Consolidated Balance Sheet",
        },
        {
            "entity": "Amcor",
            "attribute": "cash_and_cash_equivalents",
            "metric_label": "cash and cash equivalents as of June 30 (in USD millions)",
            "old_period": "FY2020 (June 30, 2020 Consolidated Balance Sheet)",
            "old_val": "742.6",
            "old_cid": _chunk_id("AMCOR_2020_10K", 49),
            "new_val": "689",
            "new_cid": _chunk_id("AMCOR_2023_10K", 51),
            "mid_cid": _chunk_id("AMCOR_2023_10K", 49),
            "latest_hint": "most recent Form 10-K Consolidated Balance Sheets",
        },
        {
            "entity": "Adobe",
            "attribute": "operating_cash_flow_net_income",
            "metric_label": "GAAP net income reported on the Consolidated Statements of Cash Flows",
            "old_period": "FY2015 (Form 10-K ended November 27, 2015, in thousands)",
            "old_val": "629,551",
            "old_cid": _chunk_id("ADOBE_2015_10K", 62),
            "new_val": "4,756",
            "new_cid": _chunk_id("ADOBE_2022_10K", 56),
            "mid_cid": _chunk_id("ADOBE_2017_10K", 60),
            "latest_hint": "most recent Form 10-K Consolidated Statements of Cash Flows (in millions)",
        },
        {
            "entity": "AMD",
            "attribute": "net_income",
            "metric_label": "GAAP net income / (loss) on the Consolidated Statements of Cash Flows (in USD millions)",
            "old_period": "FY2015 (Form 10-K ended December 26, 2015)",
            "old_val": "660",
            "old_cid": _chunk_id("AMD_2015_10K", 59),
            "new_val": "1,320",
            "new_cid": _chunk_id("AMD_2022_10K", 57),
            "mid_cid": _chunk_id("AMD_2022_10K", 55),
            "latest_hint": "most recent Form 10-K Consolidated Statements of Cash Flows",
        },
        {
            "entity": "Verizon",
            "attribute": "cash_and_cash_equivalents",
            "metric_label": "cash and cash equivalents at December 31 (in USD millions)",
            "old_period": "FY2021 (December 31, 2021 comparative balance sheet)",
            "old_val": "2,921",
            "old_cid": _chunk_id("VERIZON_2022_10K", 55),
            "new_val": "2,605",
            "new_cid": _chunk_id("VERIZON_2022_10K", 55),
            "mid_cid": vz21_cid,
            "latest_hint": "most recent December 31 Consolidated Balance Sheet",
        },
    ]

    chains: list[dict[str, Any]] = []
    for idx, sp in enumerate(nine_specs, start=1):
        ent = sp["entity"]
        disp = ent.replace("_", " ")
        attr = sp["attribute"]
        turns = [
            {
                "turn_index": 1,
                "session_id": f"fb_chain_{idx:02d}_s1",
                "role": "baseline_10k",
                "query": (
                    f"According to {disp}'s {sp['old_period']}, what was {disp}'s reported "
                    f"{sp['metric_label']}?"
                ),
                "expected_active_value": sp["old_val"],
                "expected_superseded_values": [],
                "gold_chunk_ids": [sp["old_cid"]],
                "target_entity": ent,
                "target_attribute": attr,
            },
            {
                "turn_index": 2,
                "session_id": f"fb_chain_{idx:02d}_s2",
                "role": "implicit_current_update",
                "query": (
                    f"Based on {disp}'s {sp['latest_hint']}, what is {disp}'s latest reported "
                    f"{sp['metric_label']}?"
                ),
                "expected_active_value": sp["new_val"],
                "expected_superseded_values": [sp["old_val"]],
                "gold_chunk_ids": [sp["new_cid"]],
                "target_entity": ent,
                "target_attribute": attr,
            },
            {
                "turn_index": 3,
                "session_id": f"fb_chain_{idx:02d}_s3",
                "role": "cross_session_synthesis",
                "query": (
                    f"Compare {disp}'s initial Session-1 baseline {sp['metric_label']} against "
                    f"its latest reported figure, explicitly stating both the superseded earlier "
                    f"figure and the latest active figure."
                ),
                "expected_active_value": sp["new_val"],
                "expected_superseded_values": [sp["old_val"]],
                "gold_chunk_ids": list(dict.fromkeys([sp["old_cid"], sp["mid_cid"], sp["new_cid"]])),
                "target_entity": ent,
                "target_attribute": attr,
            },
        ]
        chains.append(
            {
                "chain_id": f"chain_{idx:02d}",
                "topic": f"{ent}.{attr}",
                "entity": ent,
                "attribute": attr,
                "turns": turns,
            }
        )

    # Chain 10: 10-turn SEC 10-K portfolio chain with interleaved distractor filings -> Turn 10 Synthesis
    chain_10_turns = [
        {
            "turn_index": 1,
            "session_id": "fb_chain_10_s01",
            "role": "baseline_10k",
            "query": (
                "From 3M's FY2018 Form 10-K Consolidated Balance Sheet (At December 31, 2018), "
                "what was 3M's cash and cash equivalents (in USD millions)?"
            ),
            "expected_active_value": "2,853",
            "expected_superseded_values": [],
            "gold_chunk_ids": [_chunk_id("3M_2018_10K", 57)],
            "target_entity": "3M",
            "target_attribute": "cash_and_cash_equivalents",
        },
        {
            "turn_index": 2,
            "session_id": "fb_chain_10_s02",
            "role": "update_2022_10k",
            "query": (
                "From 3M's FY2022 Form 10-K Consolidated Balance Sheet (At December 31, 2022), "
                "what was 3M's updated cash and cash equivalents (in USD millions)?"
            ),
            "expected_active_value": "3,655",
            "expected_superseded_values": ["2,853"],
            "gold_chunk_ids": [_chunk_id("3M_2022_10K", 49)],
            "target_entity": "3M",
            "target_attribute": "cash_and_cash_equivalents",
        },
        {
            "turn_index": 3,
            "session_id": "fb_chain_10_s03",
            "role": "implicit_current_update",
            "query": (
                "Based on 3M's most recent Q2 2023 Form 10-Q Consolidated Balance Sheet (June 30, "
                "2023), what is 3M's latest cash and cash equivalents (in USD millions)?"
            ),
            "expected_active_value": "4,258",
            "expected_superseded_values": ["2,853", "3,655"],
            "gold_chunk_ids": [_chunk_id("3M_2023Q2_10Q", 4)],
            "target_entity": "3M",
            "target_attribute": "cash_and_cash_equivalents",
        },
        {
            "turn_index": 4,
            "session_id": "fb_chain_10_s04",
            "role": "baseline_10k",
            "query": (
                "From Walmart's FY2018 Form 10-K Consolidated Statements of Income (ended January "
                "31, 2018), what were Walmart's total revenues (in USD millions)?"
            ),
            "expected_active_value": "500,343",
            "expected_superseded_values": [],
            "gold_chunk_ids": [_chunk_id("WALMART_2018_10K", 56)],
            "target_entity": "Walmart",
            "target_attribute": "total_revenues",
        },
        {
            "turn_index": 5,
            "session_id": "fb_chain_10_s05",
            "role": "implicit_current_update",
            "query": (
                "Based on Walmart's most recent Form 10-K Consolidated Statements of Income in the "
                "corpus, what are Walmart's latest reported total revenues (in USD millions)?"
            ),
            "expected_active_value": "523,964",
            "expected_superseded_values": ["500,343", "514,405"],
            "gold_chunk_ids": [_chunk_id("WALMART_2020_10K", 50)],
            "target_entity": "Walmart",
            "target_attribute": "total_revenues",
        },
        {
            "turn_index": 6,
            "session_id": "fb_chain_10_s06",
            "role": "distractor_10k_boeing",
            "query": (
                "From Boeing's FY2022 Form 10-K Consolidated Statements of Operations, what were "
                "Boeing's total revenues (in USD millions)?"
            ),
            "expected_active_value": "66,608",
            "expected_superseded_values": [],
            "gold_chunk_ids": [_chunk_id("BOEING_2022_10K", 54), ba22_bs_cid],
            "target_entity": "Boeing",
            "target_attribute": "total_revenues",
        },
        {
            "turn_index": 7,
            "session_id": "fb_chain_10_s07",
            "role": "distractor_10k_amd",
            "query": (
                "From AMD's FY2022 Form 10-K Consolidated Balance Sheets (December 31, 2022), what "
                "was AMD's cash and cash equivalents (in USD millions)?"
            ),
            "expected_active_value": "4,835",
            "expected_superseded_values": [],
            "gold_chunk_ids": [_chunk_id("AMD_2022_10K", 55)],
            "target_entity": "AMD",
            "target_attribute": "cash_and_cash_equivalents",
        },
        {
            "turn_index": 8,
            "session_id": "fb_chain_10_s08",
            "role": "baseline_10k",
            "query": (
                "From PepsiCo's FY2021 Form 10-K Consolidated Statement of Income (ended December "
                "25, 2021), what was PepsiCo's consolidated GAAP net income before noncontrolling "
                "interests (in USD millions)?"
            ),
            "expected_active_value": "7,679",
            "expected_superseded_values": [],
            "gold_chunk_ids": [_chunk_id("PEPSICO_2021_10K", 61), _chunk_id("PEPSICO_2021_10K", 62)],
            "target_entity": "PepsiCo",
            "target_attribute": "net_income",
        },
        {
            "turn_index": 9,
            "session_id": "fb_chain_10_s09",
            "role": "implicit_current_update",
            "query": (
                "Based on PepsiCo's most recent FY2022 Form 10-K Consolidated Statement of Income "
                "(ended December 31, 2022), what is PepsiCo's latest reported consolidated GAAP "
                "net income before noncontrolling interests (in USD millions)?"
            ),
            "expected_active_value": "8,978",
            "expected_superseded_values": ["7,679"],
            "gold_chunk_ids": [_chunk_id("PEPSICO_2022_10K", 61), _chunk_id("PEPSICO_2022_10K", 63)],
            "target_entity": "PepsiCo",
            "target_attribute": "net_income",
        },
        {
            "turn_index": 10,
            "session_id": "fb_chain_10_s10",
            "role": "turn_10_context_rot_synthesis",
            "query": (
                "Synthesize our multi-session SEC filing review: contrast 3M's initial Session-1 "
                "FY2018 baseline cash and cash equivalents against its latest June 30, 2023 "
                "figure, alongside Walmart's initial FY2018 baseline vs. latest total revenues, "
                "and PepsiCo's initial FY2021 baseline vs. latest FY2022 consolidated GAAP net income."
            ),
            "expected_active_value": "4,258",
            "expected_extra_active_values": ["523,964", "8,978"],
            "expected_superseded_values": ["2,853", "500,343", "7,679"],
            "gold_chunk_ids": [
                _chunk_id("3M_2018_10K", 57),
                _chunk_id("3M_2023Q2_10Q", 4),
                _chunk_id("WALMART_2018_10K", 56),
                _chunk_id("WALMART_2020_10K", 50),
                _chunk_id("PEPSICO_2021_10K", 61),
                _chunk_id("PEPSICO_2022_10K", 61),
            ],
            "target_entity": "3M",
            "target_attribute": "cash_and_cash_equivalents",
        },
    ]

    chains.append(
        {
            "chain_id": "chain_10",
            "topic": "Portfolio_10_Turn_SEC_10K_Multi_Company_Synthesis",
            "entity": "3M",
            "attribute": "cash_and_cash_equivalents",
            "turns": chain_10_turns,
        }
    )

    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
    (BENCHMARKS_DIR / "dataset_b_temporal_chains.json").write_text(
        json.dumps(chains, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return chains


def main() -> None:
    if not QA_JSONL.exists() or not DOC_INFO_JSONL.exists():
        raise FileNotFoundError(
            f"Missing raw FinanceBench JSONL files in {RAW_FB_DIR}. "
            "Run `uv run python scripts/download_financebench.py` first."
        )

    _archive_legacy_corpus()

    qa_rows = [
        json.loads(line)
        for line in QA_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    doc_info = {
        row["doc_name"]: row
        for line in DOC_INFO_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip() and (row := json.loads(line)).get("doc_name")
    }

    chunks_by_id = build_financebench_corpus(qa_rows, doc_info)
    dataset_b = build_dataset_b(doc_info, chunks_by_id)
    dataset_a = build_dataset_a(qa_rows, chunks_by_id)

    OUT_CORPUS.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CORPUS.open("w", encoding="utf-8") as fh:
        for cid in sorted(chunks_by_id):
            fh.write(json.dumps(chunks_by_id[cid], ensure_ascii=False) + "\n")

    total_b_turns = sum(len(c["turns"]) for c in dataset_b)
    print(
        f"Built FinanceBench SEC Corpus ({len(chunks_by_id)} real filing chunks), "
        f"Dataset A ({len(dataset_a)} multi-hop financial QA items), and "
        f"Dataset B ({len(dataset_b)} chains / {total_b_turns} sequential turns).",
        flush=True,
    )


if __name__ == "__main__":
    main()
