from __future__ import annotations
import os
import re
import pathlib
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
load_dotenv()

# --- LLM & embeddings (OpenAI) ---
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# --- Vector store (FAISS) ---
from langchain_community.vectorstores import FAISS

# --- Splitting ---
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- YouTube transcript ---
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    TranscriptsDisabled, NoTranscriptFound, VideoUnavailable
)

# Directory for FAISS indexes
INDEX_DIR = pathlib.Path("indexes")
INDEX_DIR.mkdir(exist_ok=True)


def extract_video_id(text: str) -> str:
    """
    Accepts a raw YouTube video ID or a full URL and returns the ID.
    """
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", text):  # Video ID and URL Check
        return text
    match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", text)
    if not match:
        raise ValueError("Could not extract a valid YouTube video ID from input.")
    return match.group(1)


def fetch_youtube_transcript(video_id_or_url: str, languages: Optional[List[str]] = None) -> str:
    """
    Fetch transcript text, works even with very old youtube-transcript-api returning objects.
    """
    vid = extract_video_id(video_id_or_url)
    print(f"Fetching transcript for video ID: {vid}")
    languages = languages or ["en"]

    try:
        # checking which version is compatible for youtube-transcript-api
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            # Old versions
            chunks = YouTubeTranscriptApi.get_transcript(vid, languages=languages)
            return " ".join(c.get("text", "") for c in chunks)
        else:
            # Modern versions 
            api = YouTubeTranscriptApi()
            chunks = api.fetch(vid, languages=languages)
            return " ".join(getattr(c, "text", "") for c in chunks)
    except TranscriptsDisabled:
        raise RuntimeError("This video has transcripts disabled.")
    except NoTranscriptFound:
        raise RuntimeError("No transcript found for this video (try a different language).")
    except VideoUnavailable:
        raise RuntimeError("This video is unavailable.")
    except Exception as e:
        raise RuntimeError(f"Transcript fetch failed: {e}") from e


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 150) -> List[str]:
    """
    Split a long text into overlapping chunks according to the input user provides like 2, 4, 6 or 8.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [d.page_content for d in splitter.create_documents([text])]


def _index_path(key: str) -> pathlib.Path:
    """
    Helper: get the path to the FAISS index folder.
    """
    return INDEX_DIR / key


def build_or_load_faiss(
    docs: List[str],
    index_key: str,
    embedding_model: str = "text-embedding-3-small",
) -> FAISS:
    """
    Create (or load if exists) a FAISS index under indexes/{index_key}.
    """
    path = _index_path(index_key)
    embeddings = OpenAIEmbeddings(model=embedding_model)

    if path.exists():
        return FAISS.load_local(
            folder_path=str(path),
            embeddings=embeddings,
            allow_dangerous_deserialization=True,
        )

    metadatas = [{"source": f"chunk_{i}"} for i in range(len(docs))]
    vs = FAISS.from_texts(docs, embedding=embeddings, metadatas=metadatas)
    vs.save_local(str(path))
    return vs


def format_context(docs) -> str:
    """
    Format retrieved documents for LLM context.
    """
    lines = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", f"doc_{i}")
        lines.append(f"[{i}] ({src}) {d.page_content}")
    return "\n\n".join(lines)


def answer_question(
    query: str,
    vectorstore: FAISS,
    model: str = "gpt-4o-mini",
    k: int = 4,
    system_instructions: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Retrieves top-k chunks and asks the LLM to answer grounded in the context.
    Returns {answer, sources}.
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.get_relevant_documents(query)

    context = format_context(docs)
    sysmsg = system_instructions or (
        "You are a helpful assistant. Answer using ONLY the provided context. "
        "If the answer is not in the context, say you don't know."
    )
    prompt = (
        f"System:\n{sysmsg}\n\n"
        f"Context:\n{context}\n\n"
        f"User question:\n{query}\n\n"
        "Answer:"
    )

    llm = ChatOpenAI(model=model, temperature=0)
    resp = llm.invoke(prompt)
    answer_text = getattr(resp, "content", str(resp))

    sources = []
    for i, d in enumerate(docs, 1):
        sources.append(
            {
                "rank": i,
                "source": d.metadata.get("source", f"doc_{i}"),
                "preview": d.page_content[:240] + ("..." if len(d.page_content) > 240 else ""),
            }
        )

    return {"answer": answer_text, "sources": sources}


def build_index_from_youtube(video_id_or_url: str, index_key: Optional[str] = None) -> Dict[str, Any]:
    """
    Fetch transcript, split, build/load FAISS.
    Returns dict with {index_key, vectorstore, transcript}.
    """
    transcript = fetch_youtube_transcript(video_id_or_url)
    chunks = split_text(transcript)
    key = index_key or extract_video_id(video_id_or_url)
    vs = build_or_load_faiss(chunks, key)
    return {"index_key": key, "vectorstore": vs, "transcript": transcript}


def ask_youtube(video_id_or_url: str, question: str, k: int = 4) -> Dict[str, Any]:
    """
    One-shot helper: ensures index exists, then answers a question against it.
    """
    key = extract_video_id(video_id_or_url)
    path = _index_path(key)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    if path.exists():
        vs = FAISS.load_local(str(path), embeddings, allow_dangerous_deserialization=True)
    else:
        _ = build_index_from_youtube(video_id_or_url, key)
        vs = FAISS.load_local(str(_index_path(key)), embeddings, allow_dangerous_deserialization=True)

    return answer_question(question, vs, k=k)
