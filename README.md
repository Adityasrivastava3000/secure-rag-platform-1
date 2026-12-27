# Secure RAG Platform

A document question-answering assistant for large security and compliance documents. The goal is accurate answers with citations, role-based access to sensitive content, and a clear "I don't know" when the documents do not contain the answer.

## Documents

The project uses NIST SP 800-53, the US catalog of security and privacy controls, in two revisions. The two revisions overlap and sometimes differ, so the assistant has to tell a current document from an archived one.

| Document | Pages | Words | Status |
|---|---|---|---|
| NIST SP 800-53 Revision 5 | 492 | about 199,000 | Active |
| NIST SP 800-53 Revision 4 | 463 | about 193,000 | Archived |

## Repository contents

Everything is in `real-world-pdfs/`:

| File | Description |
|---|---|
| `NIST.SP.800-53r5.pdf`, `NIST.SP.800-53r4.pdf` | Source documents |
| `extract_pdf.py` | Extracts text page by page, with the section headings for each page, and writes a quality report |
| `*_pages.jsonl` | Extracted text, one JSON record per page |
| `*_report.json` | Page, word and character counts, nearly empty pages, and repeated header or footer lines |
| `document_metadata.csv` | Version, effective date, status and classification of each document |

## Usage

```
pip install pymupdf
python real-world-pdfs/extract_pdf.py real-world-pdfs/NIST.SP.800-53r5.pdf output
```

## Roadmap

- [x] PDF text extraction with section headings and quality reports
- [ ] Chunking with document, version and section metadata
- [ ] Hybrid retrieval: BM25 and dense embeddings, combined with reciprocal rank fusion
- [ ] Cross-encoder reranking
- [ ] Answers with citations, and a refusal when the evidence is weak
- [ ] Role-based access control, guardrails and human override
- [ ] Evaluation of retrieval quality and answer faithfulness
- [ ] Dashboard for uploading and querying documents
