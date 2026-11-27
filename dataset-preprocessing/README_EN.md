# Reproducing Technical Dataset Processing — Log and Execution Procedure

**Purpose:** personal documentation for reproducing the processing of an FB2 collection: manifest generation, text extraction, XML repair, record selection, chunking, and verification. The scripts are included **without modification**. Their historical filenames and hardcoded paths have been preserved. The dataset name is intentionally kept neutral in the description.

> Important: this is a **historical sequence of steps verified on the original machine**, not a claim that all commands can be run consecutively without consideration on an already finalized master manifest. Several steps modify CSV files, and reapplying them to the current database is incorrect. For clean reproduction, retain input snapshots or work in a new, separate copy of the project.

## 0. Environment and directories

- Windows, Python 3.13, execution from `cmd.exe` using the `py` command.
- ZIP archive root: `J:\T26\fb2.Flibusta.Net` (historical path, **unchanged**).
- Project root: `F:\FLIBUSTA_RABITQ` (historical path, **unchanged**).
- Working manifests: `F:\FLIBUSTA_RABITQ\FLIBUSTA_SEARCH\manifests\`.
- The scripts in the archive are intentionally placed **in a single `scripts/` directory**: some import neighboring `.py` files by name. They cannot be distributed across subject-specific subdirectories without modifying the code. Documentation is located in `docs/` and `docs/reference/`.
- Manifests and reports, source ZIP archives, the SQLite database, and chunk packs **are not included** — these are source and/or large working datasets; only code and documentation are included here.

## 1. Reference results of the original execution

| Check | Value |
|---|---:|
| ZIP archives | 211 |
| FB2 files (`books.csv`) | 681,408 |
| Metadata after preflight | 681,408 rows |
| Unrepaired XML errors (`0x01`) | 1,723 |
| No text (`0x04`) | 195 |
| Verified XML repairs (`0x08`) | 899 |
| Exact duplicates (`0x80`) | 14,672 (14,670 excluded according to the priority-based breakdown) |
| Candidates with matching authors (`0x10`) | 51,900 |
| Candidates with differing authors (`0x20`) | 34,213 |
| Selected for chunking | 664,820 |
| Excluded | 16,588 (2.4344%) |
| Characters in eligible books | 268,550,094,633 |
| Preflight verification | 211 ZIP archives verified, 120/120 repeated counts matched, `issues=[]` |
| Production pack for ZIP No. 0 | 46 books, 7,798 chunks, 11,551,951 characters |
| Verification of the ZIP No. 0 pack | 46/46 character-for-character matches with the source FB2 files, 0 errors |

These figures are the results of a specific historical dataset; they will differ when the process is repeated with a different set of ZIP archives. Flag bits may overlap, so their counts should not be added together.

## 2. Building the initial manifests

**Start from the source ZIP archives**, only when creating a new database:

```cmd
py F:\FLIBUSTA_RABITQ\scripts\build_flibusta_full_manifest.py
py F:\FLIBUSTA_RABITQ\scripts\compact_flibusta_manifest.py
py F:\FLIBUSTA_RABITQ\scripts\build_flibusta_book_metadata.py
```

1. `build_flibusta_full_manifest.py` — inventories ZIP archives and their entries; stable `book_id` and `zip_id` when rebuilding, with relative paths in the manifest.
2. `compact_flibusta_manifest.py` — splits the full inventory into `archives.csv` and `books.csv`.
3. `build_flibusta_book_metadata.py` — extracts metadata; historically, 52 problematic documents did not receive metadata rows; this was later corrected by preflight.

**Mandatory:** the original script versions write their results to intermediate directories under `F:\FLIBUSTA_RABITQ\manifests\...`. In the project as actually executed, the working `archives.csv`, `books.csv`, and `book_metadata.csv` files were collected together in `FLIBUSTA_SEARCH\manifests`. Before running subsequent steps, ensure that the files are actually present in the required directory. The archive does not contain a separate verified script for automatically relocating the initial files — no claim to the contrary is made.

## 3. Initial counting and correction of detected cases

```cmd
py F:\FLIBUSTA_RABITQ\scripts\add_total_chars_and_audit.py
py F:\FLIBUSTA_RABITQ\scripts\mark_flibusta_duplicates.py
py F:\FLIBUSTA_RABITQ\scripts\audit_zero_text_fb2.py
py F:\FLIBUSTA_RABITQ\scripts\audit_zero_text_fb2.py --apply
py F:\FLIBUSTA_RABITQ\scripts\recount_18_flibusta_books.py
```

- `add_total_chars_and_audit.py` — the historical initial calculation of `total_chars` and field statistics. Its coverage of XML tables was incomplete; **do not use it as the final text extractor for future chunks**.
- `mark_flibusta_duplicates.py` — initial groups based on an exact `title + total_chars` match, retained as V1: 13,527 groups and 14,629 additional copies.
- `audit_zero_text_fb2.py` — checks 213 documents with zero text length: 195 without text and 18 with previously missed text. With `--apply`, it sets `0x04` only for confirmed cases.
- `recount_18_flibusta_books.py` — a separate historical correction of exactly 18 records using `zero_text_diagnostics.csv` (retain this input report if repeating the step). **The script is necessary to reproduce the historical sequence, but new data is subsequently checked using V2.**

Do not reapply these corrections to an already finalized manifest.

## 4. XML repair and V2 recount

```cmd
py F:\FLIBUSTA_RABITQ\scripts\audit_invalid_tokens.py
py F:\FLIBUSTA_RABITQ\scripts\overnight_flibusta.py
```

- `audit_invalid_tokens.py` — separate diagnostics of 2,160 `invalid token` cases using the V1 `char_errors.csv`.
- `fb2_xml_repair.py` — **retain permanently**: deterministic XML repair for flagged documents.
- `flibusta_text_v2.py` — **retain permanently**: a unified text stream for counting and chunking. Changing this file changes the meaning of `total_chars`/`start_char`.
- `overnight_flibusta.py` — extended assessment of whether documents can be repaired; sets `0x08` only for verified books and invokes `rebuild_flibusta_v2.py`.
- `rebuild_flibusta_v2.py` — complete V2 recount and V1/V2 comparison using retained intermediate `by_zip` results. This is **not** a standalone, single-step replacement for all preceding stages.

Historical result: 899 successful repairs, 1,723 remaining errors, and `total_chars` changed for 9,558 books. The new count identified 13,561 groups and 14,672 exact duplicates. Separate report files were used for V1/V2 and must be retained when reproducing the investigation.

**Warning:** `overnight_flibusta.py` expects a specific initial dataset (including 2,160 errors); successful reapplication to a different dataset or an already finalized manifest is not guaranteed. Additional historical recovered ZIP archives were present in the checkpoints — their validity should be checked separately if the algorithm changes.

## 5. Additional duplicate detection using manifests

```cmd
py F:\FLIBUSTA_RABITQ\scripts\analyze_flibusta_manifest_duplicates.py
py F:\FLIBUSTA_RABITQ\scripts\mark_near_duplicates_manifest.py
py F:\FLIBUSTA_RABITQ\scripts\find_different_author_duplicates.py
py F:\FLIBUSTA_RABITQ\scripts\promote_flibusta_v2_to_main.py
```

- `analyze_flibusta_manifest_duplicates.py` — checks matches that disappeared after V1 and new candidates based on title, author, and a small difference in length; **does not compare book contents**.
- `mark_near_duplicates_manifest.py` — creates a separate intermediate manifest with `0x10` (matching author), without establishing text identity.
- `find_different_author_duplicates.py` — extends the search without requiring matching authors; sets `0x20` for candidates with differing authors and a length difference of up to 5%. Reports are retained separately.
- `promote_flibusta_v2_to_main.py` — merges the V2 results and candidate flags into the master `book_metadata.csv`, creating a backup.

**Neither `0x10` nor `0x20` constitutes an automatic reason for exclusion from embedding generation.**

## 6. Final audit and three finalized manifests

```cmd
py F:\FLIBUSTA_RABITQ\scripts\flibusta_preflight_finalize_v2_fixed.py --sample 120 --apply
```

Specifically, **`_v2_fixed.py`** was executed successfully; the preceding `flibusta_preflight_finalize.py` crashed when `total_chars` was empty and is not included here. The final script restored 52 metadata rows, flagged 1,723 unrepaired documents with `0x01`, verified 211 per-ZIP results, re-extracted 120 samples, and moved six backups into `_history`.

Keep only the following in the working `FLIBUSTA_SEARCH\manifests\` directory:

```text
archives.csv
books.csv
book_metadata.csv
_history/  (old copies; do not mix with finalized manifests)
```

Readiness criterion: `reports\preflight\summary.json` contains `status=APPLIED`, `issue_count=0`, `checkpoint_archives_verified=211`, and `sample_mismatches=0`. The generator reads the versions and SHA-256 checksums of the extractor and repair module from this file.

**Eligibility condition:** `(flags & 0x85)==0` and `total_chars>0`, i.e., exclude documents with errors (`0x01`), documents without text (`0x04`), and exact duplicates (`0x80`).

## 7. V3 chunking (current verified version)

```cmd
py F:\FLIBUSTA_RABITQ\scripts\generate_flibusta_chunks_v3.py --pilot 120
py F:\FLIBUSTA_RABITQ\scripts\generate_flibusta_chunks_v3.py --max-packs 1
py F:\FLIBUSTA_RABITQ\scripts\verify_flibusta_chunks.py --zip 0 --source
py F:\FLIBUSTA_RABITQ\scripts\generate_flibusta_chunks_v3.py
```

Monitor in a **second CMD window**:

```cmd
py F:\FLIBUSTA_RABITQ\scripts\monitor_flibusta_chunks.py --interval 60
```

- Target length: 1,600 characters; maximum: 1,700; no overlap; paragraphs should not be split unnecessarily.
- Tokenization is not performed on Windows; E5 has a 512-token limit, so individual chunks may be truncated on Ubuntu. Tokenization verification must not be considered complete.
- Chunks do not cross ZIP archive boundaries; one ZIP archive may contain several packs of approximately up to 50,000 chunks each.
- `start_char:uint32` — zero-based character offset in **the same** text stream used for `total_chars`.
- Temporary self-contained set: `chunks_transfer/zip_XXXXX/pack_YYYYY.jsonl.gz`, `.idx8`, `.json`.
- Permanent set: `chunk_index/zip_XXXXX/pack_YYYYY.idx8`, `.json`, `chunk_index/registry.sqlite`.
- `idx8` stores consecutive `book_id:uint32` + `start_char:uint32` pairs — 8 bytes per chunk. The position in the pack together with `first_chunk_id` determines `chunk_id`; the corresponding embedding will occupy the same row.
- `registry.sqlite` — long-term tracking of completed packs and ZIP archives. The temporary text file may be deleted after transfer and confirmation that the corresponding embeddings have been saved; **`chunk_index/` must not be deleted**.
- When stopped and resumed, V3 skips completed packs. Do not run two instances against the same registry.
- Pilot processing of 120 books produced 301,262 chunks; the ZIP No. 0 pack contained 7,798 chunks from 46 books, totaling 11,551,951 characters; verification with `--source` established exact character-for-character matches with the original extracted text stream for 46/46 books.
- This is **locally verified chunking**, not confirmation of subsequent tokenization, transfer, or embedding generation. The supplied archive contains no separate verified script for transferring data to Ubuntu and generating vectors, so these scripts are not included here.

## 8. Stopping, storage, and transfer

| Data | Retain? | Notes |
|---|---|---|
| Source ZIP archives | Yes | Primary source |
| `archives.csv`, `books.csv`, `book_metadata.csv` | Yes | Three finalized manifests |
| `flibusta_text_v2.py`, `fb2_xml_repair.py` | Yes | SHA-256 checksums must match those recorded by `preflight` |
| `reports/preflight/summary.json` | Yes | Version and readiness verification |
| `chunk_index/` with all `.idx8`, `.json`, `registry.sqlite`, `dataset.json` files | Yes | Permanent addressing index and progress tracking |
| `chunks_transfer/` containing text | Temporarily | Delete **after** confirming embedding generation on Ubuntu |
| `reports/rebuild_v2`, `reports/duplicates`, `reports/near_duplicates` | Yes, to reproduce the audit | Not directly needed for search, but necessary to establish a verifiable history |
| `__pycache__`, old experimental scripts | No | Generated/replaced |
| FP16 embeddings, RaBitQ indexes | In the future — yes | Their creation has not yet been implemented here |

**Portability:** dataset files use relative paths; `generate_flibusta_chunks_v3.py` accepts `--base` and `--library`. On a new machine, retain the contents of the data sets, including SQLite and configuration files, and supply the new root path. Historical paths in the code have been left unchanged as requested.

## 9. Important limitations

- The scripts **have not been modified**, including their historical limitations and hardcoded directory names.
- This reproduces **the actual stages**, rather than providing a single automated run from scratch: some intermediate files and verified manual file relocation steps are not represented by separate scripts.
- Applying V1/V2/the audit to the current finalized `book_metadata.csv` may alter or corrupt the resulting dataset. First make copies of all three manifests and the reports.
- Do not use the results of a new chunking algorithm with existing `total_chars` without verifying that the extractor matches; V3 uses SHA-256 verification for this purpose.
- Large-scale embedding generation **has not yet been performed or verified** within the scope of this package.

## 10. Current processing progress (2026-11-27)

Latest recorded status:

- Source dataset: 211 ZIP archives, 664,820 books eligible for processing, 268.55 billion characters.
- Generation of 768-dimensional embeddings is performed on a separate Ubuntu server.
- Embeddings for ZIP archives Nos. 1–67 and 69–72 have been generated.
- FAISS IVF32768 Q8 index: 51,987,202 vectors; construction completed for ZIP archives Nos. 1–61.
- RaBitQ2: 28 index shards built.
- RaBitQ4: 28 index shards built.
- Embedding generation and index construction for the remaining portion of the dataset are ongoing.
