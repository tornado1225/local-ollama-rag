from __future__ import annotations

import streamlit as st

from rag import build_documents
from rag import create_search_answer
from rag import search_documents


st.set_page_config(
    page_title="無料 文書検索チャット",
    page_icon="🔎",
    layout="wide",
)


def initialize_state() -> None:
    defaults = {
        "documents": [],
        "messages": [],
        "filenames": [],
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_state()


st.title("無料 文書検索チャット")

st.caption(
    "APIキー不要・外部AI API不使用の"
    "検索型チャットアプリ"
)

st.info(
    "このアプリは生成AIを使用しません。"
    "アップロードした文書から、質問に関連する記述を検索します。"
)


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
    )

    if st.button(
        "文書を登録",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    ):
        try:
            with st.spinner(
                "文書を解析しています"
            ):
                documents = build_documents(
                    uploaded_files
                )

            if not documents:
                st.error(
                    "文書からテキストを取得できませんでした。"
                )

            else:
                st.session_state.documents = documents

                st.session_state.filenames = [
                    uploaded_file.name
                    for uploaded_file in uploaded_files
                ]

                st.session_state.messages = []

                st.success(
                    f"{len(uploaded_files)}ファイル、"
                    f"{len(documents)}チャンクを登録しました。"
                )

        except Exception as error:
            st.error(
                f"文書の解析に失敗しました: {error}"
            )

    st.divider()

    st.subheader("登録済み文書")

    if st.session_state.filenames:
        for filename in st.session_state.filenames:
            st.write(f"・{filename}")
    else:
        st.caption(
            "文書はまだ登録されていません。"
        )

    top_k = st.slider(
        "検索結果数",
        min_value=1,
        max_value=5,
        value=3,
    )

    if st.button(
        "文書と会話をクリア",
        use_container_width=True,
    ):
        st.session_state.documents = []
        st.session_state.messages = []
        st.session_state.filenames = []
        st.rerun()


for message in st.session_state.messages:
    with st.chat_message(
        message["role"]
    ):
        st.markdown(
            message["content"]
        )

        results = message.get(
            "results",
            [],
        )

        if results:
            with st.expander(
                "ほかの関連箇所"
            ):
                for result in results[1:]:
                    st.markdown(
                        f"**{result['filename']}** "
                        f"（チャンク "
                        f"{result['chunk_index'] + 1}）"
                    )

                    st.write(
                        result["text"]
                    )

                    st.caption(
                        f"類似度: "
                        f"{result['score']:.3f}"
                    )


if not st.session_state.documents:
    st.info(
        "サイドバーから文書を登録してください。"
    )


question = st.chat_input(
    "文書について質問してください",
    disabled=not st.session_state.documents,
)


if question:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner(
            "文書を検索しています"
        ):
            results = search_documents(
                question=question,
                documents=(
                    st.session_state.documents
                ),
                top_k=top_k,
            )

            answer = create_search_answer(
                results
            )

        st.markdown(answer)

        if len(results) > 1:
            with st.expander(
                "ほかの関連箇所"
            ):
                for result in results[1:]:
                    st.markdown(
                        f"**{result['filename']}** "
                        f"（チャンク "
                        f"{result['chunk_index'] + 1}）"
                    )

                    st.write(
                        result["text"]
                    )

                    st.caption(
                        f"類似度: "
                        f"{result['score']:.3f}"
                    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "results": results,
        }
    )
