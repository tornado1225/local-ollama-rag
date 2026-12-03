import hashlib
import os
from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import chromadb
import httpx
from docx import Document
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434",
)

CHAT_MODEL = os.getenv(
    "OLLAMA_CHAT_MODEL",
    "qwen2.5:0.5b",
)

EMBED_MODEL = os.getenv(
    "OLLAMA_EMBED_MODEL",
    "embeddinggemma",
)

CHROMA_PATH = os.getenv(
    "CHROMA_PATH",
    "./chroma_data",
)

COLLECTION_NAME = "personal_rag"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120


Path(CHROMA_PATH).mkdir(
    parents=True,
    exist_ok=True,
)

client = chromadb.PersistentClient(
    path=CHROMA_PATH,
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={
        "hnsw:space": "cosine",
    },
)


def check_ollama() -> bool:
    """Ollamaが起動しているか確認する。"""

    try:
        response = httpx.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=5,
        )

        return response.status_code == 200

    except httpx.HTTPError:
        return False


def create_file_hash(
    filename: str,
    content: bytes,
) -> str:
    """ファイル名と内容から一意なIDを生成する。"""

    digest = hashlib.sha256()

    digest.update(filename.encode("utf-8"))
    digest.update(content)

    return digest.hexdigest()
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100


def extract_pdf(content: bytes) -> str:
    """PDFからテキストを取得する。"""

    temporary_path = Path("data") / "_temporary.pdf"
    temporary_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    reader = PdfReader(io.BytesIO(content))

    temporary_path.write_bytes(content)

    try:
        reader = PdfReader(
            str(temporary_path)
        )

        pages = [
            page.extract_text() or ""
            for page in reader.pages
        ]

        return "\n".join(pages)
    pages = [
        page.extract_text() or ""
        for page in reader.pages
    ]

    finally:
        temporary_path.unlink(
            missing_ok=True
        )
    return "\n".join(pages)


def extract_docx(content: bytes) -> str:
    """DOCXからテキストを取得する。"""
    document = Document(io.BytesIO(content))

    temporary_path = Path("data") / "_temporary.docx"
    temporary_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    return "\n".join(
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    )

    temporary_path.write_bytes(content)

    try:
        document = Document(
            str(temporary_path)
        )
def extract_plain_text(content: bytes) -> str:
    encodings = [
        "utf-8-sig",
        "utf-8",
        "cp932",
    ]

        return "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        )
    for encoding in encodings:
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue

    finally:
        temporary_path.unlink(
            missing_ok=True
        )
    return content.decode(
        "utf-8",
        errors="ignore",
    )


def extract_text(
    filename: str,
    content: bytes,
) -> str:
    """拡張子に応じてテキストを取得する。"""

    extension = Path(
        filename
    ).suffix.lower()
    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        return extract_pdf(content)
@@ -159,25 +72,40 @@ def extract_text(
        ".md",
        ".csv",
    }:
        return content.decode(
            "utf-8",
            errors="ignore",
        )
        return extract_plain_text(content)

    raise ValueError(
        f"未対応のファイル形式です: {extension}"
    )


def split_text(text: str) -> list[str]:
    """文章を重複付きのチャンクに分割する。"""
def normalize_text(text: str) -> str:
    text = text.replace("\x00", "")

    text = re.sub(
        r"\r\n?",
        "\n",
        text,
    )

    normalized = "\n".join(
        line.strip()
        for line in text.splitlines()
        if line.strip()
    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    return text.strip()


def split_text(text: str) -> list[str]:
    normalized = normalize_text(text)

    if not normalized:
        return []

@@ -190,9 +118,7 @@ def split_text(text: str) -> list[str]:
            len(normalized),
        )

        chunk = normalized[
            start:end
        ].strip()
        chunk = normalized[start:end].strip()

        if chunk:
            chunks.append(chunk)
@@ -208,361 +134,107 @@ def split_text(text: str) -> list[str]:
    return chunks


def embed_texts(
    texts: list[str],
) -> list[list[float]]:
    """Ollamaでテキストをベクトル化する。"""

    if not texts:
        return []

    response = httpx.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": texts,
        },
        timeout=300,
    )

    response.raise_for_status()

    embeddings = response.json().get(
        "embeddings"
    )

    if not embeddings:
        raise RuntimeError(
            "埋め込みベクトルを取得できませんでした。"
        )

    return embeddings


def document_exists(
    document_id: str,
) -> bool:
    """同じ文書が登録済みか確認する。"""

    result = collection.get(
        where={
            "document_id": document_id,
        },
        limit=1,
    )

    return len(
        result.get("ids", [])
    ) > 0


def register_document(
    filename: str,
    content: bytes,
) -> dict[str, Any]:
    """文書を分割してChromaDBへ登録する。"""

    document_id = create_file_hash(
        filename,
        content,
    )

    if document_exists(document_id):
        return {
            "status": "exists",
            "filename": filename,
            "chunks": 0,
        }

    text = extract_text(
        filename,
        content,
    )
def build_documents(
    uploaded_files: list[Any],
) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []

    chunks = split_text(text)
    for uploaded_file in uploaded_files:
        content = uploaded_file.getvalue()

    if not chunks:
        raise ValueError(
            "文書からテキストを取得できませんでした。"
        text = extract_text(
            uploaded_file.name,
            content,
        )

    embeddings = embed_texts(chunks)
        chunks = split_text(text)

    ids = [
        f"{document_id}-{index}"
        for index in range(len(chunks))
    ]
        for index, chunk in enumerate(chunks):
            documents.append(
                {
                    "filename": uploaded_file.name,
                    "chunk_index": index,
                    "text": chunk,
                }
            )

    metadatas = [
        {
            "document_id": document_id,
            "filename": filename,
            "chunk_index": index,
        }
        for index in range(len(chunks))
    ]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=metadatas,
    )

    return {
        "status": "created",
        "document_id": document_id,
        "filename": filename,
        "chunks": len(chunks),
    }
    return documents


def search_documents(
    question: str,
    top_k: int = 4,
    documents: list[dict[str, Any]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """質問に近い文書チャンクを検索する。"""

    count = collection.count()

    if count == 0:
    if not question.strip() or not documents:
        return []

    question_embedding = embed_texts(
        [question]
    )[0]

    result = collection.query(
        query_embeddings=[
            question_embedding
        ],
        n_results=min(top_k, count),
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    documents = result.get(
        "documents",
        [[]],
    )[0]

    metadatas = result.get(
        "metadatas",
        [[]],
    )[0]

    distances = result.get(
        "distances",
        [[]],
    )[0]

    sources: list[dict[str, Any]] = []

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances,
    ):
        sources.append(
            {
                "text": document,
                "filename": metadata.get(
                    "filename",
                    "不明",
                ),
                "chunk_index": metadata.get(
                    "chunk_index",
                    0,
                ),
                "distance": float(distance),
            }
        )

    return sources


def generate_answer(
    question: str,
    sources: list[dict[str, Any]],
    conversation: list[dict[str, str]],
) -> str:
    """検索結果を使って回答を生成する。"""

    context = "\n\n".join(
        (
            f"[資料 {index}]\n"
            f"ファイル名: {source['filename']}\n"
            f"{source['text']}"
        )
        for index, source in enumerate(
            sources,
            start=1,
        )
    )

    previous_messagesages = conversation[-6:]

    messages = [
        {
            "role": "system",
            "content": (
                "あなたは個人文書を検索するRAGアシスタントです。"
                "必ず提供された資料を根拠に日本語で回答してください。"
                "資料に答えがない場合は、"
                "「登録文書からは確認できません」と回答してください。"
                "根拠のない推測はしないでください。"
            ),
        }
    corpus = [
        document["text"]
        for document in documents
    ]

    messages.extend(previous_messages)

    messages.append(
        {
            "role": "user",
            "content": (
                f"以下は検索された参考資料です。\n\n"
                f"{context}\n\n"
                f"質問:\n{question}"
            ),
        }
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        min_df=1,
        max_features=30000,
        sublinear_tf=True,
    )

    response = httpx.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_ctx": 4096,
            },
        },
        timeout=600,
    matrix = vectorizer.fit_transform(
        corpus + [question]
    )

    response.raise_for_status()
    document_vectors = matrix[:-1]
    question_vector = matrix[-1]

    result = response.json()

    return result.get(
        "message",
        {},
    ).get(
        "content",
        "回答を生成できませんでした。",
    )


def answer_question(
    question: str,
    conversation: list[dict[str, str]],
    top_k: int = 4,
) -> dict[str, Any\]:
    """文書検索と回答生成を実行する。"""

    sources = search_documents(
        question,
        top_k,
    )

    if not sources:
        return {
            "answer": (
                "文書がまだ登録されていません。"
                "サイドバーから文書をアップロードしてください。"
            ),
            "sources": [],
        }

    answer = generate_answer(
        question,
        sources,
        conversation,
    )

    return {
        "answer": answer,
        "sources": [
            {
                "filename": source["filename"],
                "chunk_index": source["chunk_index"],
                "distance": source["distance"],
            }
            for source in sources
        ],
    }


def list_documents() -> list[dict[str, 済み文書を一覧化する。"""
    scores = cosine_similarity(
        question_vector,
        document_vectors,
    )[0]

    if collection.count() == 0:
        return []
    ranked_indexes = scores.argsort()[::-1]

    result = collection.get(
        include=["metadatas"],
    )
    results: list[dict[str, Any]] = []

    documents: dict[str, dict[str, Any]] = {}
    for index in ranked_indexes:
        score = float(scores[index])

    for metadata in result.get(
        "metadatas",
        [],
    ):
        if not metadata:
        if score <= 0:
            continue

        document_id = metadata.get(
            "document_id"
        )

        filename = metadata.get(
            "filename",
            "不明",
        )
        source = documents[int(index)]

        if not document_id:
            continue

        if document_id not in documents:
            documents[document_id] = {
                "document_id": document_id,
                "filename": filename,
                "chunks": 0,
        results.append(
            {
                **source,
                "score": score,
            }
        )

        documents[
            document_id
        ]["chunks"] += 1

    return list(
        documents.values()
    )

        if len(results) >= top_k:
            break

def delete_document(
    document_id: str,
) -> None:
    """登録文書をChromaDBから削除する。"""
    return results

    collection.delete(
        where={
            "document_id": document_id,
        }
    )

def create_search_answer(
    results: list[dict[str, Any]],
) -> str:
    if not results:
        return (
            "登録文書内に、質問と関連する記述を"
            "見つけられませんでした。"
        )

def clear_all_documents() -> None:
    """登録データを全件削除する。"""
    best = results[0]

    ids = collection.get().get(
        "ids",
        []
    return (
        "登録文書から、次の関連記述が見つかりました。\n\n"
        f"> {best['text']}\n\n"
        f"**出典:** {best['filename']} "
        f"（チャンク {best['chunk_index'] + 1}）\n\n"
        "これは生成AIによる推論ではなく、"
        "文書から検索した該当箇所です。"
    )

    if ids:
        collection.delete(ids=ids)
