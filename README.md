# LayeredVectorSearch

Local, modular, and testable layered vector search system with:
- text or PDF ingestion
- local OCR fallback for scanned PDFs
- structured extraction (`category`, `title`, canonical `attributes`)
- schema memory to keep field names stable across ingestions
- generated object descriptions
- local vector storage (SQLite)
- similarity search by free query or by selecting a stored item
- Flask UI split by functionality pages

## Core Functionality

1. Ingest an item from text or PDF.
2. Parse and normalize it into structured fields.
3. Store structured fields + raw text + embedding locally.
4. Inspect how every item is stored.
5. Retrieve similar items using:
- query text (`/search`)
- a stored item as source (`/similarity`)
6. Delete stored items from the UI.

## How Storage Works

When you ingest an item (text or PDF), the pipeline stores it in this order:

1. Acquire raw text.
- Text input: use the text directly.
- PDF input: extract with `pypdf`; if text is too sparse, use OCR fallback.
2. Structure the text with the selected LLM backend.
- Output target: `category`, `title`, `attributes`.
3. Normalize schema with memory.
- Attribute names are canonicalized and reused across ingestions (for consistency).
- New item type (new category): attributes are discovered from scratch.
- Existing item type: newly detected attributes are merged into the category catalog.
4. Generate a human-readable description from structured data.
5. Build the embedding text and generate a vector with the selected embedding backend.
6. Persist one row in SQLite with:
- `item_id`
- `category`
- `title`
- `description`
- `attributes_json` (canonical structured attributes)
- `raw_text` (original source text)
- `embedding_json` (vector)
- `created_at`

This is why the `Stored Items` page can show both raw input and normalized parsed output.
The same page also shows the **Attribute Catalog By Type**, which is the persisted list of all attributes discovered so far per category.

## How Similarity Works

Two entry points use the same ranking engine:

1. `Search Query` (`/search`):
- Query text is parsed into `category` + attributes.
- Query text is embedded.
- Candidates are ranked.
2. `Similarity` (`/similarity`):
- A stored item is selected as source.
- Its saved embedding + attributes are used as the query context.
- The source item itself is excluded from candidates.

For each candidate, scores are computed as:

`total = 0.75 * semantic + 0.25 * attribute + category_bonus`

- `semantic`: cosine similarity between vectors.
- `attribute`: field-by-field similarity on canonical attributes.
- `category_bonus`: `+0.10` for same category, `-0.10` for mismatch.

### Optional Attribute Weights (Similarity Page)

You can provide JSON weights to prioritize fields, for example:

`{"horsepower_hp": 3, "transmission": 2, "year": 1}`

Rules:
- Missing weights default to `1`.
- Weight `0` ignores that field.
- Keys are normalized to snake_case.
- Attribute score is weighted average:
  - `sum(weight * field_similarity) / sum(weights_of_query_fields)`
- If a candidate misses a weighted field, that field contributes `0` (penalizes incompleteness).

## Quick Start

From repository root:

```bash
cd /Users/marcocapusso/Documents/GitHub/LayeredVectorSearch
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
```

Run app:

```bash
python3 app.py
```

Open:

`http://127.0.0.1:5000`

## How To Use (Flask UI)

Each page includes a built-in explanation panel so the interface can also be used as quick documentation.

### 1) `Ingest` page (`/ingest`)
- Click `Seed Example Items` to load the sample dataset.
- Paste any new item description in `Ingest Text` and submit.
- Optionally upload a PDF in `Ingest PDF`.
- Optional category hints are supported for both inputs.

### 2) `Stored Items` page (`/items`)
- Inspect exactly what was stored for each item:
- `category`
- canonical parsed `attributes`
- generated `description`
- `raw_text`
- embedding preview
- Click `Delete` to remove an item.
- Click `Delete All Items` to clear the full local store in one action.
- Use `Delete Category` to remove all items of one category and its category schema catalog.
- Click `Find Similar` to jump into item-based similarity.

### 3) `Search Query` page (`/search`)
- Enter free text (for example: `Audi A3 automatic 200 HP`).
- The app shows parsed query context (`category` + attributes).
- Results include layered score breakdown:
- semantic score
- attribute score
- category score
- total score

### 4) `Similarity` page (`/similarity`)
- Select one stored item.
- Run similarity against all other stored items.
- Optionally set attribute weights (JSON) to prioritize some fields.
- Example:
  - `{"horsepower_hp": 3, "transmission": 2, "year": 1}`
- Useful for validating item-to-item retrieval quality.

### 5) `README` page (`/readme`)
- Shows the current repository `README.md` directly inside the Flask app.
- Useful when testing while keeping docs open in the same interface.

## Architecture (Modular Design)

`src/layered_vector_search/`
- `interfaces.py`: contracts for OCR, LLM structuring, embeddings, vector store
- `service.py`: ingestion and search orchestration
- `search.py`: layered ranking (semantic + category + attributes)
- `schema_memory.py`: canonical field memory across ingestions
- `sample_data.py`: shared sample items
- `components/`
- `ocr.py`: local PDF extraction + OCR fallback
- `llm.py`: rule-based local fallback + Ollama adapter
- `embedding.py`: hash embedding fallback + Ollama embedding adapter
- `vector_store.py`: SQLite storage layer

## Backend Selection (Environment Variables)

Defaults are local and test-friendly:
- `LVS_LLM_BACKEND=rule`
- `LVS_EMBEDDING_BACKEND=hash`

Configurable variables:
- `LVS_LLM_BACKEND=rule|ollama`
- `LVS_LLM_MODEL=llama3.2:3b`
- `LVS_LLM_BASE_URL=http://localhost:11434`
- `LVS_EMBEDDING_BACKEND=hash|ollama`
- `LVS_EMBEDDING_MODEL=nomic-embed-text`
- `LVS_OCR_BACKEND=pypdf_tesseract`
- `LVS_OCR_MIN_TEXT_CHARS=80`
- `LVS_VECTOR_DB_PATH=.../data/vector_store.db`
- `LVS_SCHEMA_MEMORY_PATH=.../data/schema_memory.json`
- `LVS_UPLOADS_DIR=.../data/uploads`

## Available Backends And Model Options

Backends supported directly by this project:
- LLM structuring backend:
  - `rule` (local rule-based fallback, no model server)
  - `ollama` (local Ollama text model)
- Embedding backend:
  - `hash` (deterministic local fallback)
  - `ollama` (local Ollama embedding model)

To see models currently installed on your machine:

```bash
ollama list
```

To add a model:

```bash
ollama pull <model-name>
```

Generation model examples for `LVS_LLM_MODEL` (if available in your Ollama setup):
- `llama3.2:3b`
- `llama3.1:8b`
- `mistral:7b`
- `qwen2.5:7b`
- `gemma2:9b`
- `phi3:mini`

Embedding model examples for `LVS_EMBEDDING_MODEL`:
- `nomic-embed-text`
- `mxbai-embed-large`
- `snowflake-arctic-embed`

Example profile: faster/smaller

```bash
export LVS_LLM_BACKEND=ollama
export LVS_EMBEDDING_BACKEND=ollama
export LVS_LLM_MODEL=llama3.2:3b
export LVS_EMBEDDING_MODEL=nomic-embed-text
```

Example profile: stronger reasoning/retrieval

```bash
export LVS_LLM_BACKEND=ollama
export LVS_EMBEDDING_BACKEND=ollama
export LVS_LLM_MODEL=llama3.1:8b
export LVS_EMBEDDING_MODEL=mxbai-embed-large
```

## Using Ollama Locally

Tested working profile in this project:
- LLM: `llama3.2:3b`
- Embeddings: `nomic-embed-text`

### 1) Install and start Ollama

On macOS:

```bash
brew install ollama
```

Start the Ollama server (keep this terminal open):

```bash
ollama serve
```

### 2) Pull local models

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

Verify they are available:

```bash
ollama list
```

### 3) Run Flask with Ollama backends

From repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e .

export LVS_LLM_BACKEND=ollama
export LVS_EMBEDDING_BACKEND=ollama
export LVS_LLM_MODEL=llama3.2:3b
export LVS_EMBEDDING_MODEL=nomic-embed-text
python3 app.py
```

If you did not run `pip install -e .`, use:

```bash
PYTHONPATH=src python3 app.py
```

Open:

`http://127.0.0.1:5000`

### 4) Port already in use

If `5000` is busy, run on another port:

```bash
PYTHONPATH=src python3 -c "from app import create_app; create_app().run(host='127.0.0.1', port=5051, debug=True)"
```

## OCR Notes

For scanned PDFs, install OCR extras:

```bash
pip install -e '.[ocr]'
```

On macOS, system dependencies are typically needed:

```bash
brew install tesseract poppler
```

## CLI Demo (Optional)

If you want a terminal-only end-to-end run:

```bash
python scripts/demo_workflow.py \
  --reset \
  --new-item "Audi A3 2021 190 HP automatic petrol plate ZZ555YY" \
  --query "Audi A3 automatic around 200 HP"
```

## Tests

Run all tests:

```bash
python3 -m pytest
```

## Troubleshooting

If your shell says `python: command not found`, use `python3`.

If activation fails (`.venv/bin/activate` missing), create the venv first:

```bash
python3 -m venv .venv
. .venv/bin/activate
```
