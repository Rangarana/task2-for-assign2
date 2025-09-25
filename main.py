from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Query
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Dict, Any, Optional
from vector_store import VectorStore
import uvicorn
import os
import logging
from contextlib import asynccontextmanager
from enum import Enum
import time
from fastapi import Depends, Header
from prometheus_client import Counter, Summary, generate_latest, CONTENT_TYPE_LATEST, CollectorRegistry
from fastapi.responses import Response

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    logger.info("Registered routes:")
    for route in app.routes:
        methods = getattr(route, 'methods', None)
        path = getattr(route, 'path', None)
        if methods and path:
            logger.info(f"{methods} {path}")
    # Helpful URLs
    logger.info("Base URL: http://127.0.0.1:8000")
    logger.info("Docs: http://127.0.0.1:8000/docs")
    logger.info("Health: http://127.0.0.1:8000/health")
    logger.info("Routes: http://127.0.0.1:8000/routes")
    yield
    # Shutdown
    logger.info("Application shutdown complete.")

# Initialize FastAPI app
app = FastAPI(
    title="Vector Store API",
    description="A simple vector store with chunking and semantic search capabilities",
    version="1.0.0",
    openapi_tags=[
        {"name": "Stores", "description": "Manage vector stores"},
        {"name": "Files", "description": "Upload and manage files in stores"},
        {"name": "Query", "description": "Query and describe tasks"},
    ],
    lifespan=lifespan,
)
@app.get("/test")
async def test():
    return {"status": "working"}
# Initialize the vector store (respect test-provided env path)
DB_PATH = os.environ.get("VECTOR_DB_PATH", "stores.db")
vector_store = VectorStore(db_path=DB_PATH)
DEFAULT_STORE = vector_store.create_store("default")
DEFAULT_STORE_ID = DEFAULT_STORE["id"]

# Request/Response models
class CreateStoreRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str = Field(..., min_length=1, max_length=100, description="Name of the vector store")

class StoreResponse(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str
    name: str

class FileUploadResponse(BaseModel):
    model_config = ConfigDict(extra='forbid')
    document_id: str
    chunks: int

class SearchResult(BaseModel):
    model_config = ConfigDict(extra='forbid')
    chunk_id: str
    doc_id: str
    filename: str
    seq: int
    text: str
    similarity: float

class DescribeTaskRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    task_title: str = Field(..., description="Title of the task")
    task_notes: str = Field(default="", description="Additional notes about the task")
    vector_store_id: str = Field(..., description="ID of the vector store to search")
    add_keywords: bool = Field(default=True, description="Whether to include keywords in the response")

class DescribeTaskResponse(BaseModel):
    model_config = ConfigDict(extra='forbid')
    title: str
    summary: str
    keywords: List[str]
    context: List[Dict[str, Any]]

# Uniform envelope
class EnvelopeStatus(str, Enum):
    success = "success"
    error = "error"

class ErrorInfo(BaseModel):
    model_config = ConfigDict(extra='forbid')
    code: str
    message: str

class Envelope(BaseModel):
    model_config = ConfigDict(extra='forbid')
    success: bool
    data: Optional[Any] = None
    error: Optional[ErrorInfo] = None

# Security dependency
def require_user(x_user_id: Optional[str] = Header(None, alias="X-User-Id")) -> str:
    if not x_user_id:
        raise HTTPException(status_code=401, detail="Missing X-User-Id header")
    return x_user_id

# Observability metrics (use custom registry to avoid duplication on reload)
METRICS_REGISTRY = CollectorRegistry()
VECTOR_INGEST_SECONDS = Summary('vector_ingest_seconds', 'Time spent ingesting documents', registry=METRICS_REGISTRY)
VECTOR_QUERY_SECONDS = Summary('vector_query_seconds', 'Time spent querying vectors', registry=METRICS_REGISTRY)
VECTOR_CHUNKS_TOTAL = Counter('vector_chunks_total', 'Total number of chunks ingested', registry=METRICS_REGISTRY)

# API Endpoints
@app.post("/v1/vector-stores", response_model=StoreResponse, tags=["Stores"])
async def create_store(request: CreateStoreRequest, user: str = Depends(require_user)):
    """Create a new vector store."""
    try:
        return vector_store.create_store(request.name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/v1/vector-stores/{store_id}/files", response_model=FileUploadResponse, tags=["Files"])
async def upload_file(
    store_id: str,
    file: UploadFile = File(...),
    chunk_size: int = Form(500, ge=100, le=2000, description="Number of words per chunk"),
    overlap: int = Form(50, ge=0, le=200, description="Number of words overlap between chunks"),
    user: str = Depends(require_user),
):
    """
    Upload a text file to a vector store with automatic chunking and embedding.
    
    The file will be split into overlapping chunks, and each chunk will be embedded
    using a deterministic hashing function for efficient similarity search.
    """
    try:
        if not file.filename.lower().endswith('.txt'):
            raise HTTPException(status_code=400, detail="Only .txt files are supported")
        
        content = (await file.read()).decode('utf-8')
        with VECTOR_INGEST_SECONDS.time():
            result = vector_store.add_file_to_store(
                store_id=store_id,
                filename=file.filename,
                content=content,
                chunk_size=chunk_size,
                overlap=overlap
            )
        VECTOR_CHUNKS_TOTAL.inc(result.get("chunks", 0))
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/v1/vector-stores/{store_id}/query", response_model=List[SearchResult], tags=["Query"])
async def query_store(
    store_id: str,
    q: str = Query(..., min_length=1, description="Search query"),
    top_k: int = Query(5, ge=1, le=50, description="Number of results to return"),
    user: str = Depends(require_user),
):
    """
    Search for similar chunks in a vector store.
    
    Returns the top-k most similar chunks to the query, ranked by cosine similarity
    of their embeddings to the query embedding.
    """
    try:
        with VECTOR_QUERY_SECONDS.time():
            return vector_store.query_store(store_id, q, top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/v1/tms/describe", response_model=DescribeTaskResponse, tags=["Query"])
async def describe_task(request: DescribeTaskRequest, user: str = Depends(require_user)):
    """
    Generate a task description with relevant context from the vector store.
    
    This endpoint:
    1. Searches the specified vector store for chunks relevant to the task
    2. Builds a summary combining the task notes and top chunks
    3. Optionally extracts keywords from the context
    """
    try:
        return vector_store.describe_task(
            task_title=request.task_title,
            vector_store_id=request.vector_store_id,
            add_keywords=request.add_keywords
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}

# Utility endpoint to list registered routes
@app.get("/routes")
async def list_routes():
    items = []
    for route in app.routes:
        path = getattr(route, 'path', None)
        methods = list(getattr(route, 'methods', []) or [])
        if path:
            items.append({"path": path, "methods": methods})
    # sort for stable view
    items.sort(key=lambda x: x["path"])
    return {"routes": items, "count": len(items)}

# ---------------------------
# Additional endpoints (Assignment 1-style) with envelope
# ---------------------------

class IngestDocRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    content: str
    metadata: Optional[Dict[str, Any]] = None

@app.post("/upload-txt")
async def upload_txt_compat(file: UploadFile = File(...), user: str = Depends(require_user)):
    try:
        if not file.filename.lower().endswith('.txt'):
            return Envelope(success=False, error=ErrorInfo(code="invalid_file", message="Only .txt files are supported"))
        content = (await file.read()).decode('utf-8')
        with VECTOR_INGEST_SECONDS.time():
            result = vector_store.add_file_to_store(
                store_id=DEFAULT_STORE_ID,
                filename=file.filename,
                content=content,
                chunk_size=500,
                overlap=50,
            )
        VECTOR_CHUNKS_TOTAL.inc(result.get("chunks", 0))
        return Envelope(success=True, data=result)
    except HTTPException as he:
        return Envelope(success=False, error=ErrorInfo(code="http_error", message=str(he.detail)))
    except Exception as e:
        return Envelope(success=False, error=ErrorInfo(code="server_error", message=str(e)))

@app.post("/documents/")
async def ingest_document(req: IngestDocRequest, user: str = Depends(require_user)):
    try:
        with VECTOR_INGEST_SECONDS.time():
            result = vector_store.add_file_to_store(
                store_id=DEFAULT_STORE_ID,
                filename=req.metadata.get("source", "document.json") if req.metadata else "document.json",
                content=req.content,
                chunk_size=500,
                overlap=50,
            )
        VECTOR_CHUNKS_TOTAL.inc(result.get("chunks", 0))
        return Envelope(success=True, data=result)
    except Exception as e:
        return Envelope(success=False, error=ErrorInfo(code="server_error", message=str(e)))

@app.get("/search/")
async def search_compat(query: str = Query(...), k: int = Query(2, ge=1, le=50), user: str = Depends(require_user)):
    try:
        with VECTOR_QUERY_SECONDS.time():
            results = vector_store.query_store(DEFAULT_STORE_ID, query, top_k=k)
        return Envelope(success=True, data=results)
    except Exception as e:
        return Envelope(success=False, error=ErrorInfo(code="server_error", message=str(e)))

@app.get("/describe/")
async def describe_compat(query: str = Query(...), k: int = Query(2, ge=1, le=50), include_keywords: bool = Query(True), user: str = Depends(require_user)):
    try:
        with VECTOR_QUERY_SECONDS.time():
            desc = vector_store.describe_task(
                task_title=query,
                task_notes="",
                vector_store_id=DEFAULT_STORE_ID,
                top_k=k,
                add_keywords=include_keywords,
            )
        # If keywords not requested, drop the field for test expectation
        if not include_keywords and "keywords" in desc:
            desc = {k2: v2 for k2, v2 in desc.items() if k2 != "keywords"}
        return Envelope(success=True, data=desc)
    except Exception as e:
        return Envelope(success=False, error=ErrorInfo(code="server_error", message=str(e)))

@app.get("/metrics")
async def metrics():
    return Response(generate_latest(METRICS_REGISTRY), media_type=CONTENT_TYPE_LATEST)

if __name__ == "__main__":
    print(f"Starting server at http://127.0.0.1:8000")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)