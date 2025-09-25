# Mini Vector Store with SQLite

A lightweight vector store implementation using SQLite with chunking and semantic search capabilities. This project uses a deterministic, pure-Python hashing-based embedding (no external ML models, no numpy) and exposes endpoints for adding documents, searching for similar content, and generating task descriptions based on context.

## Features

- **Document Storage**: Store documents with optional metadata
- **Automatic Chunking**: Documents are automatically split into overlapping chunks
- **Semantic Search**: Find similar content using deterministic hashing embeddings (unigram+bigram hashed vectors)
- **Task Description**: Generate task descriptions based on similar context chunks
- **REST API**: Easy-to-use HTTP endpoints for all functionality
- **Security**: All mutating and read endpoints require the `X-User-Id` header
- **Observability**: Prometheus metrics for ingest/query latency and total chunk count
- **Uniform Responses**: All successful responses are wrapped in a success envelope

## Installation

1. Clone the repository
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Configuration

- `VECTOR_DB_PATH`: set this environment variable to change the SQLite file path used by the service. Example:

```bash
set VECTOR_DB_PATH=dev_store.db  # Windows PowerShell: $env:VECTOR_DB_PATH = "dev_store.db"
uvicorn main:app --reload
```

## Usage

### Starting the Server

```bash
uvicorn main:app --reload
```

The server will start at `http://localhost:8000` with interactive API documentation available at `http://localhost:8000/docs`.

### Security

All endpoints (except `/health/` and `/metrics`) require the header:

```
X-User-Id: <your-user-id>
```

Assume multi-tenant later; for now, the presence of the header is required.

### Uniform Response Envelope

All successful responses return:

```json
{
  "success": true,
  "data": { /* endpoint-specific payload */ }
}
```

All errors return:

```json
{
  "success": false,
  "error": { "code": <int>, "message": <string> }
}
```

### API Endpoints

#### Add a Document

```http
POST /documents/
X-User-Id: demo
Content-Type: application/json

{
  "content": "Your document text goes here...",
  "metadata": {
    "title": "Document Title",
    "author": "Author Name"
  }
}

Response 200:
{
  "success": true,
  "data": { "document_id": 1 }
}
```

#### Search for Similar Content

```http
GET /search/?query=your search query&k=3
X-User-Id: demo

Response 200:
{
  "success": true,
  "data": [
    {
      "chunk_id": 1,
      "chunk_text": "...",
      "document_id": 1,
      "full_document": "...",
      "similarity": 0.87
    }
  ]
}
```

#### Describe a Task

```http
GET /describe/?query=task to describe&k=3&include_keywords=true
X-User-Id: demo

Response 200:
{
  "success": true,
  "data": {
    "task_description": "...",
    "confidence": "medium",
    "average_similarity": 0.42,
    "context_chunks": [ { "text": "...", "similarity": 0.5, "document_id": 1 } ],
    "summary": "...",
    "keywords": ["term1", "term2"]
  }
}
```

#### Upload a .txt File

```http
POST /upload-txt
X-User-Id: demo
Content-Type: multipart/form-data

file=@tiny.txt

Response 200:
{
  "success": true,
  "data": { "document_id": 2, "chunks": 1 }
}
```

### Example Usage with Python

```python
import requests

headers = {"X-User-Id": "demo"}

# Add a document
response = requests.post(
    "http://localhost:8000/documents/",
    headers=headers,
    json={
        "content": "Machine learning is a method of data analysis that automates analytical model building...",
        "metadata": {"topic": "Machine Learning"}
    }
)
print(response.json())  # {"success": true, "data": {"document_id": 1}}

# Search for similar content
response = requests.get(
    "http://localhost:8000/search/",
    headers=headers,
    params={"query": "What is AI?", "k": 2}
)
print(response.json())  # {"success": true, "data": [ ...results... ]}

# Describe a task
response = requests.get(
    "http://localhost:8000/describe/",
    headers=headers,
    params={"query": "Explain machine learning", "k": 2, "include_keywords": True}
)
print(response.json())  # {"success": true, "data": { ...fields... }}
```

## How It Works

1. **Document Processing**:
   - Documents are split into overlapping chunks (500 words by default, with 50-word overlap)
   - Each chunk is converted to a vector using a pure-Python hashing trick over unigrams and bigrams (fixed-size vector, default 256 dims)
   - Vectors are normalized and stored as JSON arrays in SQLite

2. **Semantic Search**:
   - The search query is embedded using the same hashing function
   - Cosine similarity is computed in Python between the query vector and each stored chunk vector
   - Results are ranked by similarity score

3. **Task Description**:
   - Finds the most relevant document chunks for the given task
   - Generates a confidence score based on similarity
   - Returns a structured response with the task description and supporting context

## Dependencies

- FastAPI: Web framework for building the API
- SQLite: Embedded database for storage (via Python stdlib `sqlite3`)
- Uvicorn: ASGI server
- Pydantic: Data validation (v2)
- prometheus-client: Metrics exposition at `/metrics`

No compiled dependencies (e.g., numpy) or external embedding models are required.

## License

MIT

---

## Metrics

- `vector_ingest_seconds` (Histogram): Time spent ingesting documents
- `vector_query_seconds` (Histogram): Time spent executing vector queries
- `vector_chunks_total` (Counter): Total number of chunks stored

Scrape endpoint: `GET /metrics`

## Database Schema (ER Diagram)

```text
┌───────────────┐               ┌──────────────┐
│  documents    │               │   chunks     │
├───────────────┤               ├──────────────┤
│ id (PK)       │◄────────┐     │ id (PK)      │
│ content (TEXT)│         │     │ document_id  │───┐ FK → documents.id
│ metadata (TEXT)         │     │ chunk_text   │
│ created_at    │         │     │ chunk_index  │
└───────────────┘         │     │ embedding    │ (JSON array string)
                           │     └──────────────┘
                           └───────────────────────────────
```

## Testing

Run the test suite:

```bash
pip install -r requirements.txt
pytest -q
```

What the tests cover:

- Upload a tiny `.txt` and verify returned chunk count is >= 1.
- Search returns `k` results ordered by similarity (non-increasing).
- Describe returns non-empty `summary` and, if requested, non-empty `keywords`.
