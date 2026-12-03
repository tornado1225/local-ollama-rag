from __future__ import annotations
import streamlit as st
from rag import build_documents, search_documents, create_answer, EMBED_MODEL, CHAT_MODEL

st.set_page_config(page_title="高精度ローカルRAG", page_icon="🔎", layout="wide")
for k,v in {"documents":[],"messages":[],"filenames":[]}.items():
    if k not in st.session_state: st.session_state[k]=v
st.title("高精度ローカルRAG")
st.caption(f"Hybrid BM25 + Embedding + Ollama | 回答: {CHAT_MODEL} | 埋め込み: {EMBED_MODEL}")
with st.sidebar:
    files=st.file_uploader("文書", type=["pdf","docx","txt","md","csv"], accept_multiple_files=True)
    if st.button("文書を登録", type="primary", use_container_width=True, disabled=not files):
        try:
            with st.spinner("文書を分割しています..."):
                docs=build_documents(files)
            if not docs: st.error("テキストを取得できませんでした。画像PDFにはOCRが必要です。")
            else:
                st.session_state.documents=docs
                st.session_state.filenames=[f.name for f in files]
                st.session_state.messages=[]
                st.success(f"{len(files)}ファイル / {len(docs)}チャンク")
        except Exception as e: st.error(f"登録失敗: {e}")
    top_k=st.slider("検索チャンク数",3,10,5)
    if st.button("クリア", use_container_width=True):
        st.session_state.documents=[]; st.session_state.messages=[]; st.session_state.filenames=[]; st.rerun()
    if st.session_state.filenames:
        st.subheader("登録済み")
        for name in st.session_state.filenames: st.write(f"・{name}")
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("results"):
            with st.expander("検索根拠"):
                for i,r in enumerate(m["results"],1):
                    st.markdown(f"**[資料{i}] {r['filename']} / p.{r['page']} / chunk {r['chunk_index']+1}**")
                    st.write(r["text"])
                    st.caption(f"dense={r['dense_score']:.3f} / BM25={r['bm25_score']:.3f}")
q=st.chat_input("文書について質問", disabled=not st.session_state.documents)
if q:
    st.session_state.messages.append({"role":"user","content":q})
    with st.chat_message("user"): st.markdown(q)
    with st.chat_message("assistant"):
        try:
            with st.spinner("検索・回答生成中..."):
                results=search_documents(q, st.session_state.documents, top_k)
                answer=create_answer(q, results)
            st.markdown(answer)
            with st.expander("検索根拠"):
                for i,r in enumerate(results,1):
                    st.markdown(f"**[資料{i}] {r['filename']} / p.{r['page']} / chunk {r['chunk_index']+1}**")
                    st.write(r["text"])
                    st.caption(f"dense={r['dense_score']:.3f} / BM25={r['bm25_score']:.3f}")
        except Exception as e:
            answer=f"処理に失敗しました。Ollamaが起動し、モデルが取得済みか確認してください。詳細: {e}"
            results=[]; st.error(answer)
    st.session_state.messages.append({"role":"assistant","content":answer,"results":results})
