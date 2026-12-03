# Local Ollama RAG Improved

無料・ローカルの高精度RAGです。BM25とOllama埋め込みをRRFで統合し、取得根拠だけから回答します。

## 起動
```bash
ollama pull embeddinggemma
ollama pull qwen2.5:3b
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## 精度改善点
- 段落を尊重した900文字チャンク / 180文字重複
- 日本語向けBM25と意味検索のハイブリッド
- Reciprocal Rank Fusionで順位統合
- 類似チャンク除去
- 低温度回答、根拠限定、資料番号引用
- PDFページ番号保持

PC性能に余裕があれば `CHAT_MODEL` を `qwen2.5:7b` に変更すると回答品質が上がります。
