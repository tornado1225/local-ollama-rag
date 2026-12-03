from __future__ import annotations

import streamlit as st

from rag import BuildError
from rag import DocumentChunk
from rag import SearchResult
from rag import build_documents
from rag import create_search_answer
from rag import search_documents


# ============================================================
# ページ設定
# ============================================================

st.set_page_config(
    page_title="無料 文書検索チャット",
    page_icon="🔎",
    layout="wide",
)


# ============================================================
# セッション状態
# ============================================================

def initialize_state() -> None:
    """
    Streamlitのセッション状態を初期化する。
    """
    defaults = {
        "documents": [],
        "messages": [],
        "filenames": [],
        "build_errors": [],
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_state()


# ============================================================
# 表示用関数
# ============================================================

def unique_filenames(
    documents: list[DocumentChunk],
) -> list[str]:
    """
    文書一覧から重複しないファイル名一覧を作成する。
    """
    return list(
        dict.fromkeys(
            document["filename"]
            for document in documents
        )
    )


def render_build_errors(
    errors: list[BuildError],
) -> None:
    """
    ファイル読み込みエラーを表示する。
    """
    if not errors:
        return

    with st.expander(
        f"読み込めなかったファイル: {len(errors)}件",
        expanded=True,
    ):
        for error in errors:
            st.error(
                f"{error['filename']}: "
                f"{error['message']}"
            )


def render_search_results(
    results: list[SearchResult],
    *,
    skip_first: bool = True,
) -> None:
    """
    検索結果を表示する。

    create_search_answer()ですでに最上位結果を表示しているため、
    通常は先頭要素を除外して表示する。
    """
    visible_results = (
        results[1:]
        if skip_first
        else results
    )

    if not visible_results:
        return

    with st.expander(
        "ほかの関連箇所",
        expanded=False,
    ):
        for position, result in enumerate(
            visible_results,
            start=2 if skip_first else 1,
        ):
            st.markdown(
                f"### 検索結果 {position}"
            )

            st.markdown(
                f"**ファイル:** `{result['filename']}`  \n"
                f"**チャンク:** {result['chunk_index'] + 1}  \n"
                f"**類似度:** {result['score']:.3f}"
            )

            st.text(
                result["text"]
            )

            st.divider()


def render_message(
    message: dict,
) -> None:
    """
    保存済みのチャットメッセージを表示する。
    """
    role = message.get(
        "role",
        "assistant",
    )

    content = message.get(
        "content",
        "",
    )

    with st.chat_message(role):
        st.markdown(content)

        results = message.get(
            "results",
            [],
        )

        if role == "assistant" and results:
            render_search_results(
                results,
                skip_first=True,
            )


def clear_all_data() -> None:
    """
    登録文書、会話、エラーをすべて削除する。
    """
    st.session_state.documents = []
    st.session_state.messages = []
    st.session_state.filenames = []
    st.session_state.build_errors = []


# ============================================================
# ヘッダー
# ============================================================

st.title("無料 文書検索チャット")

st.caption(
    "APIキー不要・外部AI API不使用の"
    "ローカル文書検索アプリ"
)

st.info(
    "このアプリは生成AIを使用しません。"
    "アップロードした文書をTF-IDFで検索し、"
    "質問に関連する記述を表示します。"
)


# ============================================================
# サイドバー
# ============================================================

with st.sidebar:
    st.header("文書を読み込む")

    uploaded_files = st.file_uploader(
        "PDF・DOCX・TXT・MD・CSV",
        type=[
            "pdf",
            "docx",
            "txt",
            "md",
            "csv",
        ],
        accept_multiple_files=True,
        help=(
            "スキャン画像だけで構成されたPDFには"
            "対応していません。"
        ),
    )

    register_clicked = st.button(
        "文書を登録",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    )

    if register_clicked:
        with st.spinner(
            "文書を解析しています..."
        ):
            documents, errors = build_documents(
                uploaded_files
            )

        st.session_state.build_errors = errors

        if documents:
            st.session_state.documents = documents
            st.session_state.filenames = unique_filenames(
                documents
            )

            # 文書が変わったため過去の検索結果を削除する
            st.session_state.messages = []

            st.success(
                f"{len(st.session_state.filenames)}ファイル、"
                f"{len(documents)}チャンクを登録しました。"
            )

        else:
            # 登録に失敗した場合、以前の文書を意図せず
            # 消さないように既存データは維持する
            st.error(
                "登録できる文書がありませんでした。"
            )

        render_build_errors(errors)

    elif st.session_state.build_errors:
        render_build_errors(
            st.session_state.build_errors
        )

    st.divider()

    st.subheader("登録済み文書")

    if st.session_state.filenames:
        for filename in st.session_state.filenames:
            st.write(
                f"・{filename}"
            )

        st.caption(
            f"合計 {len(st.session_state.documents)}チャンク"
        )
    else:
        st.caption(
            "文書はまだ登録されていません。"
        )

    st.divider()

    st.subheader("検索設定")

    top_k = st.slider(
        "検索結果数",
        min_value=1,
        max_value=10,
        value=3,
        step=1,
        help=(
            "質問に対して表示する関連箇所の最大件数です。"
        ),
    )

    min_score = st.slider(
        "最低類似度",
        min_value=0.0,
        max_value=1.0,
        value=0.03,
        step=0.01,
        format="%.2f",
        help=(
            "値を大きくすると、関連性が高い結果だけを"
            "表示します。結果が出ない場合は下げてください。"
        ),
    )

    st.divider()

    if st.button(
        "文書と会話をクリア",
        use_container_width=True,
        disabled=(
            not st.session_state.documents
            and not st.session_state.messages
        ),
    ):
        clear_all_data()
        st.rerun()


# ============================================================
# 会話履歴
# ============================================================

for saved_message in st.session_state.messages:
    render_message(saved_message)


# ============================================================
# 文書未登録時の案内
# ============================================================

if not st.session_state.documents:
    st.info(
        "サイドバーから文書を選択し、"
        "「文書を登録」を押してください。"
    )


# ============================================================
# 質問入力と検索
# ============================================================

question = st.chat_input(
    "登録文書について質問してください",
    disabled=not st.session_state.documents,
)

if question:
    normalized_question = question.strip()

    if normalized_question:
        user_message = {
            "role": "user",
            "content": normalized_question,
        }

        st.session_state.messages.append(
            user_message
        )

        with st.chat_message("user"):
            st.markdown(normalized_question)

        with st.chat_message("assistant"):
            with st.spinner(
                "文書を検索しています..."
            ):
                try:
                    results = search_documents(
                        question=normalized_question,
                        documents=st.session_state.documents,
                        top_k=top_k,
                        min_score=min_score,
                    )

                    answer = create_search_answer(
                        results
                    )

                except Exception as error:
                    results = []
                    answer = (
                        "文書の検索中にエラーが発生しました。\n\n"
                        f"`{type(error).__name__}: {error}`"
                    )

            st.markdown(answer)

            if results:
                render_search_results(
                    results,
                    skip_first=True,
                )

        assistant_message = {
            "role": "assistant",
            "content": answer,
            "results": results,
        }

        st.session_state.messages.append(
            assistant_message
        )
