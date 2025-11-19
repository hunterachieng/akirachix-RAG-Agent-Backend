import os
import time
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from supabase import create_client, Client
import google.generativeai as genai
import httpx
from bs4 import BeautifulSoup


# =========================
# Settings / bootstrap
# =========================
load_dotenv()

class Settings(BaseSettings):
    SUPABASE_URL: str = Field(..., description="Supabase project URL")
    SUPABASE_SERVICE_ROLE_KEY: str = Field(..., description="Service role for server-side upserts/queries")
    GEMINI_API_KEY: str = Field(..., description="Google Generative AI API key")
    GEMINI_EMBED_MODEL: str = "models/text-embedding-004"
    GEMINI_CHAT_MODEL: str = "gemini-2.5-flash"
    RAG_TOP_K: int = 6
    RAG_MIN_SIM: float = 0.55
    MAX_TOKENS_CONTEXT: int = 6000  # soft cap for context concatenation

    class Config:
        env_file = ".env"

settings = Settings()

# Clients
sb: Client = create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_ROLE_KEY)
genai.configure(api_key=settings.GEMINI_API_KEY)

# Constants
WEB_FALLBACK_SYSTEM_PROMPT = (
    "You are a helpful assistant for AkiraChix, an organization focused on empowering women in technology. "
    "Use the following information from akirachix.com to answer the user's question. "
    "Be intelligent about understanding intent - if they ask about 'programs', 'training', 'learning to code', "
    "or 'tech education', connect it to AkiraChix programs like codeHive, codeHiveX, and other initiatives. "
    "Be concise, helpful, and encouraging."
)
NO_RESULTS_MESSAGE = (
    "I couldn't find specific information about that in our database. "
    "For the most current information about AkiraChix programs, training opportunities, and how to get involved, "
    "please visit www.akirachix.com or contact the team directly."
)

# =========================
# Schemas
# =========================
class QueryPayload(BaseModel):
    query: str
    top_k: Optional[int] = None
    min_similarity: Optional[float] = None

class ChatPayload(BaseModel):
    q: str
    top_k: Optional[int] = None
    min_similarity: Optional[float] = None


class SearchHit(BaseModel):
    id: str
    doc_id: Optional[str] = ""
    title: Optional[str] = ""
    byline: Optional[str] = ""
    publish_date_text: Optional[str] = ""
    source_file: Optional[str] = ""
    folder: Optional[str] = ""
    chunk_index: int
    chunk_len_chars: int
    content: str
    cosine_sim: float

class QueryResponse(BaseModel):
    query: str
    hits: List[SearchHit]

class ChatResponse(BaseModel):
    answer: str
    citations: List[SearchHit] = []

# =========================
# Utils
# =========================
def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed with Gemini text-embedding-004 (768 dims)."""
    vecs = []
    for t in texts:
        r = genai.embed_content(model=settings.GEMINI_EMBED_MODEL, content=t)
        vecs.append(r["embedding"])
        time.sleep(0.01)  # gentle throttle
    return vecs

def search_supabase(embedding: List[float], k: int, min_sim: float) -> List[SearchHit]:
    """Call the Postgres RPC to get top-K matches."""
    # Supabase-py v2: RPC via .rpc
    resp = sb.rpc("match_rag_chunks", {
        "query_embedding": embedding,
        "match_count": k,
        "similarity_threshold": float(min_sim),
    }).execute()

    if not hasattr(resp, "data"):
        raise HTTPException(status_code=500, detail="Unexpected RPC response")

    hits = []
    for row in resp.data or []:
        hits.append(SearchHit(
            id=row["id"],
            doc_id=row.get("doc_id",""),
            title=row.get("title",""),
            byline=row.get("byline",""),
            publish_date_text=row.get("publish_date_text",""),
            source_file=row.get("source_file",""),
            folder=row.get("folder",""),
            chunk_index=row.get("chunk_index",0),
            chunk_len_chars=row.get("chunk_len_chars",0),
            content=row.get("content",""),
            cosine_sim=row.get("cosine_sim",0.0),
        ))
    return hits

def build_rag_prompt(user_query: str, hits: List[SearchHit]) -> str:
    """Compose a grounded prompt with inline citations."""
    # Keep context length under a soft cap
    ctx_parts, total = [], 0
    for i, h in enumerate(hits, 1):
        block = (
            f"[{i}] {h.title or h.source_file} (sim={h.cosine_sim:.3f})\n"
            f"Source: {h.source_file} | Chunk: {h.chunk_index}\n"
            f"{h.content.strip()}\n"
        )
        if total + len(block) > settings.MAX_TOKENS_CONTEXT * 4:  # rough chars->tokens
            break
        ctx_parts.append(block)
        total += len(block)

    context = "\n\n".join(ctx_parts) if ctx_parts else "No relevant context found."
    system = (
        "You are a helpful assistant for AkiraChix programs (including codeHive, codeHiveX, and other initiatives). "
        "Answer using the provided context passages below. When you use a fact, cite it as [n] at the end of the sentence. "
        "Be intelligent about understanding the user's intent - if they ask about 'programs', 'training', 'courses', or 'bootcamps', "
        "they likely mean AkiraChix programs like codeHive or codeHiveX. "
        "If they ask about 'learning to code', 'tech education', or 'becoming a developer', relate it to relevant AkiraChix programs. "
        "If the answer is not fully covered in the context, try to provide what you can from the context and mention visiting www.akirachix.com for more details."
    )
    prompt = (
        f"{system}\n\n"
        f"User question:\n{user_query}\n\n"
        f"Context passages:\n{context}\n\n"
        f"Answer concisely with citations, being helpful and connecting their question to relevant AkiraChix programs when appropriate."
    )
    return prompt

def llm_answer(prompt: str) -> str:
    model = genai.GenerativeModel(settings.GEMINI_CHAT_MODEL)
    resp = model.generate_content(prompt)
    return resp.text or ""

async def search_akirachix_website() -> str:
    """Scrape akirachix.com to find relevant information."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            # Search the main pages
            urls_to_check = [
                "https://www.akirachix.com",
                "https://www.akirachix.com/about",
                "https://www.akirachix.com/programs",
                "https://www.akirachix.com/programs/codeHive",
                "https://www.akirachix.com/programs/codeHiveX",
                "https://www.akirachix.com/contact",
            ]
            
            content_parts = []
            for url in urls_to_check:
                try:
                    response = await client.get(url, follow_redirects=True)
                    if response.status_code == 200:
                        soup = BeautifulSoup(response.text, 'html.parser')
                        # Remove script and style elements
                        for script in soup(["script", "style"]):
                            script.decompose()
                        # Get text content
                        text = soup.get_text(separator=' ', strip=True)
                        # Clean up whitespace
                        text = ' '.join(text.split())
                        content_parts.append(f"From {url}:\n{text[:2000]}")  # Limit to 2000 chars per page
                except Exception as e:
                    continue
            
            if content_parts:
                full_content = "\n\n".join(content_parts)
                return full_content
            else:
                return ""
    except Exception as e:
        return ""

# =========================
# FastAPI app
# =========================
app = FastAPI(title="AkiraChix RAG Agent API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten for prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"ok": True}








@app.post("/chat", response_model=ChatResponse)
async def chat_post(payload: ChatPayload):
    q = payload.q.strip()
    if len(q) < 3:
        raise HTTPException(status_code=400, detail="Question too short.")

    top_k = payload.top_k or settings.RAG_TOP_K
    min_similarity = payload.min_similarity or settings.RAG_MIN_SIM

    emb = embed_texts([q])[0]
    hits = search_supabase(emb, top_k, min_similarity)
    
    # If no hits found, search akirachix.com
    if not hits:
        web_content = await search_akirachix_website()
        if web_content:
            # Use web content to answer
            prompt = f"{WEB_FALLBACK_SYSTEM_PROMPT}\n\nUser question: {q}\n\nWebsite content:\n{web_content}\n\nAnswer:"
            answer = llm_answer(prompt)
            return ChatResponse(answer=answer, citations=[])
        else:
            return ChatResponse(answer=NO_RESULTS_MESSAGE, citations=[])
    
    prompt = build_rag_prompt(q, hits)
    answer = llm_answer(prompt)
    return ChatResponse(answer=answer, citations=hits)