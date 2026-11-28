# M1 - Data Collection, Cleaning and Chunking

> Public snapshot: The original HTML downloads are omitted. Revision links, source attribution, and archival checksums are retained. The prepared text and any resulting excerpts in this snapshot mask email addresses without changing character offsets.

## 1. Dataset Overview

This dataset contains English-language tourism information about Hong Kong, collected from Wikivoyage. Four documents were selected to provide both general and regional travel information.

| Document ID | Title | Description |
|---|---|---|
| DOC01 | Hong Kong | General travel information about Hong Kong |
| DOC02 | Kowloon | Tourism information about Kowloon |
| DOC03 | New Territories | Regional attractions and travel information |
| DOC04 | Lantau Island | Attractions and travel information about Lantau Island |

The four cleaned documents contain **320,243 characters** in total.

The prepared dataset includes the original HTML sources, cleaned text, document metadata, a document manifest, two chunking outputs (Strategies A and B), and a candidate question-answer (QA) file for downstream evaluation.

## 2. Data Sources

All four documents were collected from English Wikivoyage. Fixed revision IDs were used so that the source versions can be identified and the collection process can be reproduced.

| Document ID | Document title | Wikivoyage revision ID |
|---|---|---:|
| DOC01 | Hong Kong | 5431932 |
| DOC02 | Kowloon | 5435962 |
| DOC03 | New Territories | 5435967 |
| DOC04 | Lantau Island | 5351791 |

Source website: <https://en.wikivoyage.org/>

The source content is distributed under the **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)** license. When redistributing or adapting the content, retain appropriate attribution, identify the source and license, and comply with the license terms.

License information: <https://creativecommons.org/licenses/by-sa/4.0/>

The original HTML files and their metadata JSON files are stored in `data/raw/`. The metadata records source and collection information, including the revision identifier, source URL, retrieval timestamp, file size, SHA-256 hash, and license information where available. The SHA-256 hash can be used to check whether a downloaded raw file has changed.

## 3. Data Collection

The collection scripts use Python and the Requests library to retrieve the selected Wikivoyage revisions.

The four source pages were downloaded using revision-specific URLs. The original HTML files were retained without modifying their contents.

The collection process records the following information in the corresponding metadata files:

- Document ID and title
- Wikivoyage page and revision identifiers
- Source URL
- Retrieval timestamp
- Original HTML file size
- SHA-256 hash
- License information

The raw files are stored in `data/raw/`:

- `doc01_wikivoyage_hong_kong.html`
- `doc02_wikivoyage.html`
- `doc03_wikivoyage.html`
- `doc04_wikivoyage.html`
- `doc01_metadata.json` through `doc04_metadata.json`

Keeping the original HTML alongside the processed text makes it possible to trace cleaned content back to its source document.

## 4. Data Cleaning

BeautifulSoup was used to parse the downloaded HTML and extract the main article content. The main content container was identified using the selector:

`#mw-content-text .mw-parser-output`

The cleaning process included the following steps:

1. Removing scripts, styles, navigation elements, and other non-article page components.
2. Removing editing controls and irrelevant interface elements.
3. Excluding routebox tables and map-related elements that do not provide suitable continuous article text for this dataset.
4. Extracting article headings and paragraphs.
5. Preserving useful lists and tables where appropriate.
6. Normalizing whitespace and punctuation.
7. Saving the cleaned article text as UTF-8 text files.

The cleaned documents are stored in `data/clean/`:

| Output file | Description |
|---|---|
| `DOC01.txt` | Cleaned Hong Kong article |
| `DOC02.txt` | Cleaned Kowloon article |
| `DOC03.txt` | Cleaned New Territories article |
| `DOC04.txt` | Cleaned Lantau Island article |
| `DOC01_clean_stats.json` to `DOC04_clean_stats.json` | Per-document cleaning statistics |

The four cleaned text files contain 320,243 characters in total. The original HTML files remain in `data/raw/` for traceability.

## 5. Chunking Strategies

Two chunking strategies were implemented to prepare the documents for downstream embedding and retrieval experiments. The strategies use different target chunk sizes while keeping the overlap fixed, allowing their retrieval performance to be compared under the same source corpus.

| Parameter | Strategy A | Strategy B |
|---|---:|---:|
| Target chunk size | 800 characters | 1,600 characters |
| Overlap | 100 characters | 100 characters |
| Total chunks | 506 | 225 |
| Average chunk length | 727.40 characters | 1,517.16 characters |
| Minimum chunk length | 412 characters | 207 characters |
| Maximum chunk length | 799 characters | 1,598 characters |

The chunking process uses content boundaries where possible, including paragraph and line boundaries. Section information is retained so that each chunk carries context about its position in the source document.

Each JSONL record contains the following fields:

| Field | Description |
|---|---|
| `chunk_id` | Unique identifier for the chunk |
| `doc_id` | Identifier of the source document |
| `chunk_index` | Chunk sequence number within the document |
| `text` | Chunk text |
| `source` | Source URL |
| `location` | Section or heading location in the source document |
| `strategy_id` | Chunking strategy identifier (`A` or `B`) |
| `start_char` | Starting character offset in the cleaned source text |
| `end_char` | Ending character offset in the cleaned source text |
| `char_count` | Number of characters in the chunk |

The two outputs are stored in:

- `data/chunks/A.jsonl`
- `data/chunks/B.jsonl`

## 6. Data Validation

Both chunking outputs were validated using the M1 validation script. The checks covered:

- JSONL parsing
- Presence of required metadata fields
- Unique chunk identifiers
- Non-empty chunk text
- Chunk length limits
- Document coverage
- Character-offset correspondence between each chunk and its cleaned source text

The validation results were:

| Validation item | Strategy A | Strategy B |
|---|---:|---:|
| Total chunks | 506 | 225 |
| Documents covered | 4 | 4 |
| Offset correspondence errors | 0 | 0 |
| Validation errors | 0 | 0 |
| Result | PASS | PASS |

The chunk samples were also inspected to check the output fields, source information, section locations, text content, and character counts. The interface check passed for both strategies.

These results confirm that both chunk files passed the implemented M1 structural and offset checks. They do not, by themselves, measure embedding quality or retrieval effectiveness; those are evaluated in the downstream project stages.

## 7. Candidate QA Dataset

A candidate question-answer dataset was prepared to support the subsequent retrieval and evaluation stages of the RAG pipeline. Four candidate questions were developed from the four collected Wikivoyage documents, with one question representing each document.

The questions cover different information-retrieval requirements:

| Question ID | Source document | Topic | Main information required |
|---|---|---|---|
| M1_Q01 | DOC01 - Hong Kong | Main districts and island groups | Identify five geographical areas |
| M1_Q02 | DOC02 - Kowloon | Tsim Sha Tsui waterfront | Identify notable sights and experiences |
| M1_Q03 | DOC03 - New Territories | NT Cycle Track Network | Retrieve a distance and two locations |
| M1_Q04 | DOC04 - Lantau Island | Local communities | Identify four communities and their characteristics |

Each QA record contains the following fields:

| Field | Description |
|---|---|
| `qid` | Unique question identifier |
| `question` | Candidate question |
| `reference_answer` | Expected reference answer based on the source |
| `doc_id` | Identifier of the source document |
| `source_title` | Title of the source document |
| `section` | Relevant source section |
| `gold_evidence` | Description of the supporting evidence |
| `gold_evidence_text` | Relevant text excerpt from the source |
| `chunk_id_A` | Corresponding evidence chunk identifier(s) in Strategy A |
| `chunk_id_B` | Corresponding evidence chunk identifier(s) in Strategy B |
| `chunk_mapping_status` | Status of the question-to-chunk mapping |

The chunk mappings connect each candidate question to the source evidence represented in both chunking strategies. This allows the same candidate questions and reference evidence to be used when comparing retrieval results from Strategy A and Strategy B.

The candidate QA file is stored at:

`data/m1_candidate_qa_mapped.jsonl`

These four questions are **candidate evaluation materials prepared by M1**, not the complete final evaluation set. They should be passed to M5 for review, verification, and possible inclusion in the final evaluation dataset. M5 is responsible for consolidating and managing the project-level evaluation set.

## 8. Output Structure

The current M1 working directory is organized as follows:

```text
GroupProject/
│
├── data/
│   ├── chunks/
│   │   ├── A.jsonl
│   │   └── B.jsonl
│   │
│   ├── clean/
│   │   ├── DOC01.txt
│   │   ├── DOC01_clean_stats.json
│   │   ├── DOC02.txt
│   │   ├── DOC02_clean_stats.json
│   │   ├── DOC03.txt
│   │   ├── DOC03_clean_stats.json
│   │   ├── DOC04.txt
│   │   └── DOC04_clean_stats.json
│   │
│   ├── raw/
│   │   ├── doc01_metadata.json
│   │   ├── doc01_wikivoyage_hong_kong.html
│   │   ├── doc02_metadata.json
│   │   ├── doc02_wikivoyage.html
│   │   ├── doc03_metadata.json
│   │   ├── doc03_wikivoyage.html
│   │   ├── doc04_metadata.json
│   │   └── doc04_wikivoyage.html
│   │
│   ├── m1_candidate_qa_mapped.jsonl
│   └── manifest.csv
│
├── docs/
│   └── data_notes.md
│
├── examples/
│   └── (currently empty; reserved for future examples)
│
├── src/
│   ├── build_manifest.py
│   ├── clean_all_sources.py
│   ├── clean_source.py
│   ├── download_additional_sources.py
│   ├── download_source.py
│   ├── inspect_all_sources.py
│   ├── inspect_chunk_samples.py
│   ├── inspect_map_table.py
│   ├── inspect_source.py
│   ├── query_revisions.py
│   ├── validate_chunks.py
│   └── __init__.py
│
├── prepare.py
└── __init__.py
```

The `data/raw/` directory contains the downloaded source HTML files and metadata. The `data/clean/` directory contains the extracted text and cleaning statistics. The `data/chunks/` directory contains the A/B chunking outputs. The `data/` directory also contains the document manifest and the M1 candidate QA file.

The `docs/` directory contains this dataset documentation. The `src/` directory contains the data collection, inspection, cleaning, manifest-generation, and validation scripts. The root-level `prepare.py` runs the A/B chunking process.

The `examples/` directory currently exists but is empty. No example script is included in the current M1 implementation.

## 9. Reproducibility

The main scripts used in the current M1 workflow are:

| Script | Purpose |
|---|---|
| `src/download_source.py` | Downloads the main Hong Kong source revision |
| `src/download_additional_sources.py` | Downloads the Kowloon, New Territories, and Lantau source revisions |
| `src/inspect_source.py` | Inspects the downloaded HTML structure |
| `src/inspect_all_sources.py` | Inspects the collected source documents |
| `src/clean_source.py` | Cleans an individual source document |
| `src/clean_all_sources.py` | Cleans all four source documents |
| `src/build_manifest.py` | Generates `data/manifest.csv` |
| `prepare.py` | Generates Strategy A and Strategy B chunks |
| `src/validate_chunks.py` | Validates the generated chunk files |
| `src/inspect_chunk_samples.py` | Inspects sample records from both chunking outputs |
| `src/query_revisions.py` | Queries Wikivoyage revision information |
| `src/inspect_map_table.py` | Inspects routebox/map table structure |

The main processing sequence, when the source files are to be collected again, is:

```powershell
python src\download_source.py
python src\download_additional_sources.py
python src\clean_all_sources.py
python src\build_manifest.py
python prepare.py
python src\validate_chunks.py
python src\inspect_chunk_samples.py
```

The inspection scripts are supplementary checks and are not all required to regenerate the dataset. The candidate QA file is a separately prepared evaluation artifact; it is not generated by the chunking script.

The raw HTML files, fixed revision IDs, metadata, cleaning statistics, and processing scripts provide the basis for reproducing the M1 data-preparation workflow. The validation script can be run after chunk generation to check the resulting files.

## 10. Notes and Limitations

- The dataset focuses on tourism-related information about Hong Kong and its selected regions. It is not a general-purpose knowledge base.
- Some information may overlap between the general Hong Kong guide and the regional guides.
- Strategy A and Strategy B differ in target chunk size while using the same source documents and overlap setting. They are intended for comparative retrieval experiments.
- The source content corresponds to the selected Wikivoyage revisions. Travel details, transport information, opening hours, prices, and other time-sensitive information may have changed since those revisions.
- The candidate QA file contains four M1-prepared questions only. It is not the complete project evaluation set and requires review by M5.
- Chunk validation checks structural consistency and source-offset correspondence. It does not establish that every chunk is semantically optimal or that either strategy will achieve better retrieval performance.
- The source material is subject to the CC BY-SA 4.0 license. Redistribution and adaptation must follow the license terms, including attribution and share-alike requirements.
