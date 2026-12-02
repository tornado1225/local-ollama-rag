import streamlit as st

from rag import CHAT_MODEL
from rag import EMBED_MODEL
from rag import answer_question
from rag import check_ollama
from rag import clear_all_documents
from rag import delete_document
from rag import list_documents
from rag import register_document


st.set_page_config(
    page_title="Personal Local RAG",
    page_icon="💬",
    layout="wide",
)

st.title("Personal Local RAG")
st.caption(
    "Ollama + ChromaDBで動く完全ローカルRAG"
)


if "messages" not in st.session_state:
    st.session_state.messages = []


with st.sidebar:
    st.header("システム")

    if check_ollama():
        st.success("Ollamaに接続済み")
    else:
        st.error(
            "Ollamaに接続できません。"
        )

        st.code(
            "ollama serve",
            language="bash",
        )

    st.write(
        f"回答モデル: `{CHAT_MODEL}`"
    )

    st.write(
        f"埋め込みモデル: `{EMBED_MODEL}`"
    )

    st.divider()

    st.header("文書登録")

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
        "選択した文書を登録",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files,
    ):
        if not check_ollama():
            st.error(
                "Ollamaを起動してください。"
            )

        else:
            progress = st.progress(0)

            for index, uploaded_file in enumerate(
                uploaded_files
            ):
                try:
                    result = register_document(
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                    )

                    if result["status"] == "exists":
                        st.info(
                            f"{uploaded_file.name}は"
                            "登録済みです。"
                        )
                    else:
                        st.success(
                            f"{uploaded_file.name}: "
                            f"{result['chunks']}チャンク登録"
                        )

                except Exception as error:
                    st.error(
                        f"{uploaded_file.name}: {error}"
                    )

                progress.progress(
                    (index + 1)
                    / len(uploaded_files)
                )

            st.rerun()

    st.divider()

    st.header("登録済み文書")

    documents = list_documents()

    if not documents:
        st.caption(
            "登録済み文書はありません。"
        )

    for document in documents:
        col1, col2 = st.columns(
            [4, 1]
        )

        with col1:
            st.write(
                f"**{document['filename']}**"
            )

            st.caption(
                f"{document['chunks']}チャンク"
            )

        with col2:
            if st.button(
                "削除",
                key=(
                    "delete_"
                    f"{document['document_id']}"
                ),
            ):
                delete_document(
                    document["document_id"]
                )

                st.rerun()

    if documents:
        st.divider()

        if st.button(
            "全文書を削除",
            use_container_width=True,
        ):
            clear_all_documents()
            st.session_state.messages = []
            st.rerun()


for message in st.session_state.messages:
    with st.chat_message(
        message["role"]
    ):
        st.markdown(
            message["content"]
        )

        if message.get("sources"):
            with st.expander("参照文書"):
                for source in message["sources"]:
                    st.write(
                        f"- {source['filename']} "
                        f"/ チャンク "
                        f"{source['chunk_index'] + 1}"
                    )


question = st.chat_input(
    "登録文書について質問してください"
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
        if not check_ollama():
            answer = (
                "Ollamaに接続できません。"
                "ターミナルで `ollama serve` を"
                "実行してください。"
            )

            sources = []

        else:
            with st.spinner(
                "文書を検索して回答を生成しています"
            ):
                try:
                    conversation = [
                        {
                            "role": message["role"],
                            "content": message["content"],
                        }
                        for message in (
                            st.session_state.messages[:-1]
                        )
                    ]

                    result = answer_question(
                        question,
                        conversation,
                    )

                    answer = result["answer"]
                    sources = result["sources"]

                except Exception as error:
                    answer = (
                        "エラーが発生しました。\n\n"
                        f"`{error}`"
                    )

                    sources = []

        st.markdown(answer)

        if sources:
            with st.expander("参照文書"):
                for source in sources:
                    st.write(
                        f"- {source['filename']} "
                        f"/ チャンク "
                        f"{source['chunk_index'] + 1}"
                    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
        }
    )
