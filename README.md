# Personal Local RAG

Ollama、ChromaDB、Streamlitを使用した、
完全ローカル動作の個人用RAGチャットアプリです。

外部AI APIを使用しないため、
API利用料金は発生しません。

## 機能

- ブラウザ上のチャットUI
- PDF対応
- DOCX対応
- TXT対応
- Markdown対応
- CSV対応
- 複数ファイル登録
- ChromaDBへのローカル永続保存
- 参照ファイル表示
- 会話履歴
- 登録文書の削除
- 外部APIキー不要

## 構成

```text
Streamlit
├── Ollama
│   ├── qwen2.5:0.5b
│   └── embeddinggemma
└── ChromaDB
```

## 必要環境

- Python 3.11または3.12
- Ollama
- Git

## セットアップ

### 1. リポジトリを取得

```bash
git clone https://github.com/tornado1225/local-ollama-rag.git
cd local-ollama-rag
```

### 2. モデルを取得

```bash
ollama pull qwen2.5:0.5b
ollama pull embeddinggemma
```

### 3. 仮想環境を作成

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 4. ライブラリをインストール

```bash
pip install -r requirements.txt
```

### 5. アプリを起動

```bash
streamlit run app.py
```

ブラウザで以下を開きます。

```text
http://localhost:8501
```

## プライバシー

アップロードした文書、ChromaDBデータ、チャット処理は
ローカルPC内で扱われます。

`data`と`chroma_data`の実データは
`.gitignore`によってGitHubの対象外になっています。

## 注意

スキャン画像だけで作られたPDFにはOCR処理が必要です。
このバージョンでは、テキストを選択できるPDFを対象としています。
