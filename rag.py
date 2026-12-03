from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any, TypedDict

from docx import Document
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 設定
# ============================================================

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100

# 関連性が低すぎる検索結果を除外するための最低類似度
# 文書によって適切な値が変わるため、必要に応じて調整してください。
MIN_SEARCH_SCORE = 0.03

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".csv",
}


# ============================================================
# 型定義
# ============================================================

class DocumentChunk(TypedDict):
    filename: str
    chunk_index: int
    text: str


class SearchResult(DocumentChunk):
    score: float


class BuildError(TypedDict):
    filename: str
    message: str


# ============================================================
# ファイルからのテキスト抽出
# ============================================================

def extract_pdf(content: bytes) -> str:
    """
    PDFファイルからテキストを抽出する。

    スキャン画像だけで構成されたPDFには対応しない。
    """
    reader = PdfReader(io.BytesIO(content))

    pages: list[str] = []

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception as error:
            raise ValueError(
                f"PDFの{page_number}ページ目を読み取れませんでした: {error}"
            ) from error

        if page_text.strip():
            pages.append(page_text)

    return "\n\n".join(pages)


def extract_docx(content: bytes) -> str:
    """
    DOCXファイルから段落と表のテキストを抽出する。
    """
    document = Document(io.BytesIO(content))

    texts: list[str] = []

    # 通常の段落
    for paragraph in document.paragraphs:
        paragraph_text = paragraph.text.strip()

        if paragraph_text:
            texts.append(paragraph_text)

    # 表
    for table in document.tables:
        for row in table.rows:
            cells = [
                cell.text.strip()
                for cell in row.cells
            ]

            non_empty_cells = [
                cell
                for cell in cells
                if cell
            ]

            if non_empty_cells:
                texts.append(" | ".join(non_empty_cells))

    return "\n".join(texts)


def extract_plain_text(content: bytes) -> str:
    """
    TXT、Markdown、CSVなどのテキストファイルを読み込む。

    一般的な日本語Windows環境の文字コードも考慮する。
    """
    encodings = [
        "utf-8-sig",
        "utf-8",
        "cp932",
        "shift_jis",
    ]

    for encoding in encodings:
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue

    # すべて失敗した場合は、読み取れない文字を置換して処理を継続する
    return content.decode(
        "utf-8",
        errors="replace",
    )


def extract_text(
    filename: str,
    content: bytes,
) -> str:
    """
    拡張子に応じてファイルからテキストを抽出する。
    """
    if not filename:
        raise ValueError(
            "ファイル名を取得できませんでした。"
        )

    if not content:
        raise ValueError(
            "ファイルの内容が空です。"
        )

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"未対応のファイル形式です: {extension or '拡張子なし'}"
        )

    if extension == ".pdf":
        return extract_pdf(content)

    if extension == ".docx":
        return extract_docx(content)

    return extract_plain_text(content)


# ============================================================
# テキストの正規化とチャンク分割
# ============================================================

def normalize_text(text: str) -> str:
    """
    検索しやすい形式にテキストを正規化する。
    """
    text = text.replace("\x00", "")

    # 改行コードを統一
    text = re.sub(
        r"\r\n?",
        "\n",
        text,
    )

    # 行内の連続した空白を1文字にする
    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    # 空白だけの行を整理する
    text = re.sub(
        r"\n[ \t]+\n",
        "\n\n",
        text,
    )

    # 3行以上の連続改行を2行にする
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    return text.strip()


def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    テキストをオーバーラップ付きのチャンクに分割する。
    """
    if chunk_size <= 0:
        raise ValueError(
            "chunk_sizeは1以上で指定してください。"
        )

    if chunk_overlap < 0:
        raise ValueError(
            "chunk_overlapは0以上で指定してください。"
        )

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlapはchunk_sizeより小さくしてください。"
        )

    normalized = normalize_text(text)

    if not normalized:
        return []

    chunks: list[str] = []
    start = 0

    while start < len(normalized):
        provisional_end = min(
            start + chunk_size,
            len(normalized),
        )

        end = provisional_end

        # チャンクの途中で文章を切断しにくくする
        if provisional_end < len(normalized):
            search_start = start + (chunk_size // 2)

            candidates = [
                normalized.rfind("\n", search_start, provisional_end),
                normalized.rfind("。", search_start, provisional_end),
                normalized.rfind("！", search_start, provisional_end),
                normalized.rfind("？", search_start, provisional_end),
                normalized.rfind(".", search_start, provisional_end),
            ]

            sentence_end = max(candidates)

            if sentence_end > start:
                end = sentence_end + 1

        chunk = normalized[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(normalized):
            break

        next_start = end - chunk_overlap

        # 万が一endが進まない場合でも無限ループを防止する
        start = max(
            next_start,
            start + 1,
        )

    return chunks


# ============================================================
# 文書データの作成
# ============================================================

def build_documents(
    uploaded_files: list[Any],
) -> tuple[list[DocumentChunk], list[BuildError]]:
    """
    アップロードファイルをチャンク化する。

    1ファイルが失敗しても、ほかのファイルの処理は続行する。

    Returns:
        documents:
            正常に作成できたチャンク一覧
        errors:
            読み込みに失敗したファイルの一覧
    """
    documents: list[DocumentChunk] = []
    errors: list[BuildError] = []

    for uploaded_file in uploaded_files:
        filename = getattr(
            uploaded_file,
            "name",
            "ファイル名不明",
        )

        try:
            content = uploaded_file.getvalue()

            text = extract_text(
                filename=filename,
                content=content,
            )

            chunks = split_text(text)

            if not chunks:
                errors.append(
                    {
                        "filename": filename,
                        "message": (
                            "テキストを抽出できませんでした。"
                            "スキャンPDFの場合はOCRが必要です。"
                        ),
                    }
                )
                continue

            for index, chunk in enumerate(chunks):
                documents.append(
                    {
                        "filename": filename,
                        "chunk_index": index,
                        "text": chunk,
                    }
                )

        except Exception as error:
            errors.append(
                {
                    "filename": filename,
                    "message": str(error),
                }
            )

    return documents, errors


# ============================================================
# 文書検索
# ============================================================

def search_documents(
    question: str,
    documents: list[DocumentChunk],
    top_k: int = 3,
    min_score: float = MIN_SEARCH_SCORE,
) -> list[SearchResult]:
    """
    TF-IDFとコサイン類似度を使って関連チャンクを検索する。
    """
    normalized_question = question.strip()

    if not normalized_question:
        return []

    if not documents:
        return []

    if top_k <= 0:
        return []

    min_score = max(
        0.0,
        min(float(min_score), 1.0),
    )

    corpus = [
        document["text"]
        for document in documents
        if document.get("text", "").strip()
    ]

    if not corpus:
        return []

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        min_df=1,
        max_features=30000,
        sublinear_tf=True,
    )

    try:
        matrix = vectorizer.fit_transform(
            corpus + [normalized_question]
        )
    except ValueError:
        # 有効な語彙を作れない文書だった場合
        return []

    document_vectors = matrix[:-1]
    question_vector = matrix[-1]

    scores = cosine_similarity(
        question_vector,
        document_vectors,
    )[0]

    ranked_indexes = scores.argsort()[::-1]

    results: list[SearchResult] = []

    for raw_index in ranked_indexes:
        index = int(raw_index)
        score = float(scores[index])

        if score < min_score:
            continue

        source = documents[index]

        results.append(
            {
                "filename": source["filename"],
                "chunk_index": source["chunk_index"],
                "text": source["text"],
                "score": score,
            }
        )

        if len(results) >= top_k:
            break

    return results


# ============================================================
# 回答文の作成
# ============================================================

def escape_markdown_code(text: str) -> str:
    """
    インラインコード内で表示する文字列を簡易的にエスケープする。
    """
    return text.replace("`", "ʼ")


def create_search_answer(
    results: list[SearchResult],
) -> str:
    """
    最上位の検索結果から、Streamlit表示用のMarkdownを作成する。
    """
    if not results:
        return (
            "登録文書内に、質問と関連する記述を"
            "見つけられませんでした。\n\n"
            "質問の表現を変えるか、別のキーワードで"
            "検索してください。"
        )

    best = results[0]

    quoted_text = "\n".join(
        f"> {line}" if line.strip() else ">"
        for line in best["text"].splitlines()
    )

    safe_filename = escape_markdown_code(
        best["filename"]
    )

    return (
        "登録文書から、次の関連記述が見つかりました。\n\n"
        f"{quoted_text}\n\n"
        f"**出典:** `{safe_filename}`  \n"
        f"**チャンク:** {best['chunk_index'] + 1}  \n"
        f"**類似度:** {best['score']:.3f}\n\n"
        "これは生成AIによる回答ではなく、"
        "登録文書から検索した該当箇所です。"
    )
