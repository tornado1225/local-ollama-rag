from __future__ import annotations
import io, re, hashlib
from pathlib import Path
from typing import Any
import numpy as np
import ollama
from docx import Document
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

EMBED_MODEL = "embeddinggemma"
CHAT_MODEL = "qwen2.5:3b"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 180

def extract_text(filename: str, content: bytes) -> list[tuple[int, str]]:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]
    if ext == ".docx":
        doc = Document(io.BytesIO(content))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        return [(1, text)]
    if ext in {".txt", ".md", ".csv"}:
        for enc in ("utf-8-sig", "utf-8", "cp932"):
            try:
                return [(1, content.decode(enc))]
            except UnicodeDecodeError:
                pass
        return [(1, content.decode("utf-8", errors="ignore"))]
    raise ValueError(f"未対応の形式です: {ext}")

def normalize(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()

def split_text(text: str) -> list[str]:
    text = normalize(text)
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current = [], ""
    for p in paragraphs:
        if len(current) + len(p) + 1 <= CHUNK_SIZE:
            current = (current + "\n" + p).strip()
        else:
            if current: chunks.append(current)
            carry = current[-CHUNK_OVERLAP:] if current else ""
            current = (carry + "\n" + p).strip()
            while len(current) > CHUNK_SIZE:
                chunks.append(current[:CHUNK_SIZE])
                current = current[CHUNK_SIZE-CHUNK_OVERLAP:]
    if current: chunks.append(current)
    return chunks

def build_documents(uploaded_files: list[Any]) -> list[dict[str, Any]]:
    docs=[]
    for f in uploaded_files:
        for page, page_text in extract_text(f.name, f.getvalue()):
            for i, chunk in enumerate(split_text(page_text)):
                docs.append({"id": hashlib.sha1(f"{f.name}:{page}:{i}:{chunk}".encode()).hexdigest(),
                             "filename": f.name, "page": page, "chunk_index": i, "text": chunk})
    return docs

def _tokens(text: str) -> list[str]:
    # Japanese-friendly: words plus character bigrams
    text = normalize(text).lower()
    words = re.findall(r"[a-z0-9_]+|[一-龥ぁ-んァ-ヶー]+", text)
    chars = re.sub(r"\s+", "", text)
    return words + [chars[i:i+2] for i in range(max(0, len(chars)-1))]

def embed_texts(texts: list[str]) -> np.ndarray:
    res = ollama.embed(model=EMBED_MODEL, input=texts)
    arr = np.asarray(res["embeddings"], dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)

def search_documents(question: str, documents: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
    if not question.strip() or not documents: return []
    texts=[d["text"] for d in documents]
    bm25=BM25Okapi([_tokens(t) for t in texts])
    bm=np.asarray(bm25.get_scores(_tokens(question)), dtype=float)
    doc_vecs=embed_texts(texts)
    q_vec=embed_texts([question])[0]
    dense=doc_vecs @ q_vec
    # Reciprocal Rank Fusion avoids incompatible score scales.
    fused=np.zeros(len(documents), dtype=float)
    for scores, weight in ((bm, 0.45), (dense, 0.55)):
        order=np.argsort(scores)[::-1]
        for rank, idx in enumerate(order): fused[idx] += weight/(60+rank+1)
    candidates=np.argsort(fused)[::-1][:max(top_k*4, 12)]
    selected=[]
    for idx in candidates:
        # reject very weak semantic matches; retain exact-keyword hits
        if dense[idx] < 0.15 and bm[idx] <= 0: continue
        # diversity: avoid near-duplicate adjacent chunks
        if selected and max(float(doc_vecs[idx] @ doc_vecs[j]) for j in selected) > 0.94: continue
        selected.append(int(idx))
        if len(selected) >= top_k: break
    return [{**documents[i], "score": float(fused[i]), "dense_score": float(dense[i]), "bm25_score": float(bm[i])} for i in selected]

def create_answer(question: str, results: list[dict[str, Any]]) -> str:
    if not results:
        return "登録文書内に回答根拠を見つけられませんでした。質問を言い換えるか、対象文書を追加してください。"
    context="\n\n".join(
        f"[資料{i}] ファイル={r['filename']} ページ={r['page']} チャンク={r['chunk_index']+1}\n{r['text']}"
        for i,r in enumerate(results,1)
    )
    system="""あなたは文書検索アシスタントです。必ず提示された資料だけを根拠に日本語で回答してください。
資料にない内容は推測せず「資料からは確認できません」と答えてください。
重要な主張の直後に [資料1] の形式で引用を付けてください。簡潔かつ具体的に答えてください。"""
    user=f"質問: {question}\n\n資料:\n{context}"
    res=ollama.chat(model=CHAT_MODEL, messages=[{"role":"system","content":system},{"role":"user","content":user}],
                    options={"temperature":0.1, "num_ctx":8192})
    return res["message"]["content"].strip()
