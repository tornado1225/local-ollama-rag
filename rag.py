from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

from docx import Document
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


CHUNK_SIZE = 700
CHUNK_OVERLAP = 100


def extract_pdf(content: bytes) -> str:
    reader = PdfReader(io.BytesIO(content))

    pages = [
        page.extract_text() or ""
        for page in reader.pages
    ]

    return "\n".join(pages)


def extract_docx(content: bytes) -> str:
    document = Document(io.BytesIO(content))

    return "\n".join(
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    )


def extract_plain_text(content: bytes) -> str:
    encodings = [
        "utf-8-sig",
        "utf-8",
        "cp932",
    ]

    for encoding in encodings:
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue

    return content.decode(
        "utf-8",
        errors="ignore",
    )


def extract_text(
    filename: str,
    content: bytes,
) -> str:
    extension = Path(filename).suffix.lower()

    if extension == ".pdf":
        return extract_pdf(content)

    if extension == ".docx":
        return extract_docx(content)

    if extension in {
        ".txt",
        ".md",
        ".csv",
    }:
        return extract_plain_text(content)

    raise ValueError(
        f"未対応のファイル形式です: {extension}"
    )


def normalize_text(text: str) -> str:
    text = text.replace("\x00", "")

    text = re.sub(
        r"\r\n?",
        "\n",
        text,
    )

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

    chunks: list[str] = []
    start = 0

    while start < len(normalized):
        end = min(
            start + CHUNK_SIZE,
            len(normalized),
        )

        chunk = normalized[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(normalized):
            break

        start = max(
            end - CHUNK_OVERLAP,
            start + 1,
        )

    return chunks


def build_documents(
    uploaded_files: list[Any],
) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []

    for uploaded_file in uploaded_files:
        content = uploaded_file.getvalue()

        text = extract_text(
            uploaded_file.name,
            content,
        )

        chunks = split_text(text)

        for index, chunk in enumerate(chunks):
            documents.append(
                {
                    "filename": uploaded_file.name,
                    "chunk_index": index,
                    "text": chunk,
                }
            )

    return documents


def search_documents(
    question: str,
    documents: list[dict[str, Any]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    if not question.strip() or not documents:
        return []

    corpus = [
        document["text"]
        for document in documents
    ]

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        min_df=1,
        max_features=30000,
        sublinear_tf=True,
    )

    matrix = vectorizer.fit_transform(
        corpus + [question]
    )

    document_vectors = matrix[:-1]
    question_vector = matrix[-1]

    scores = cosine_similarity(
        question_vector,
        document_vectors,
    )[0]

    ranked_indexes = scores.argsort()[::-1]

    results: list[dict[str, Any]] = []

    for index in ranked_indexes:
        score = float(scores[index])

        if score <= 0:
            continue

        source = documents[int(index)]

        results.append(
            {
                **source,
                "score": score,
            }
        )

        if len(results) >= top_k:
            break

    return results


def create_search_answer(
    results: list[dict[str, Any]],
) -> str:
    if not results:
        return (
            "登録文書内に、質問と関連する記述を"
            "見つけられませんでした。"
        )

    best = results[0]

    return (
        "登録文書から、次の関連記述が見つかりました。\n\n"
        f"> {best['text']}\n\n"
        f"**出典:** {best['filename']} "
        f"（チャンク {best['chunk_index'] + 1}）\n\n"
        "これは生成AIによる推論ではなく、"
        "文書から検索した該当箇所です。"
    )
