import os
import io
import tempfile

import ollama
import streamlit as st

try:
    import chromadb
    from chromadb.utils.embedding_functions.ollama_embedding_function import (
        OllamaEmbeddingFunction,
    )
except ImportError:
    import sqlite3
    import json
    import numpy as np

    class OllamaEmbeddingFunction:
        def __init__(self, url=None, model_name="mxbai-embed-large:latest"):
            self.model_name = model_name

        def __call__(self, input_texts):
            embeddings = []
            for text in input_texts:
                response = ollama.embeddings(model=self.model_name, prompt=text)
                embeddings.append(response["embedding"])
            return embeddings

    class SimpleCollection:
        def __init__(self, name, embedding_function):
            self.name = name
            self.embedding_function = embedding_function
            self.db_path = f"./{name}_store.db"
            self._init_db()

        def _init_db(self):
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    document TEXT,
                    metadata TEXT,
                    embedding TEXT
                )
                """
            )
            conn.commit()
            conn.close()

        def upsert(self, documents, metadatas, ids):
            embeddings = self.embedding_function(documents)
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            for doc_id, doc, meta, emb in zip(ids, documents, metadatas, embeddings):
                cursor.execute(
                    "INSERT OR REPLACE INTO documents (id, document, metadata, embedding) VALUES (?, ?, ?, ?)",
                    (doc_id, doc, json.dumps(meta), json.dumps(emb)),
                )
            conn.commit()
            conn.close()

        def query(self, query_texts, n_results=10):
            query_embeddings = self.embedding_function(query_texts)
            q_emb = np.array(query_embeddings[0])

            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT id, document, metadata, embedding FROM documents")
            rows = cursor.fetchall()
            conn.close()

            if not rows:
                return {
                    "documents": [[]],
                    "metadatas": [[]],
                    "ids": [[]],
                    "distances": [[]],
                }

            results = []
            for doc_id, doc, meta_str, emb_str in rows:
                emb = np.array(json.loads(emb_str))
                dot_val = np.dot(q_emb, emb)
                norm_q = np.linalg.norm(q_emb)
                norm_emb = np.linalg.norm(emb)
                cosine_sim = (
                    dot_val / (norm_q * norm_emb)
                    if norm_q > 0 and norm_emb > 0
                    else 0.0
                )
                distance = 1.0 - cosine_sim
                results.append(
                    {
                        "id": doc_id,
                        "document": doc,
                        "metadata": json.loads(meta_str),
                        "distance": distance,
                    }
                )

            results.sort(key=lambda x: x["distance"])
            results = results[:n_results]

            return {
                "documents": [[r["document"] for r in results]],
                "metadatas": [[r["metadata"] for r in results]],
                "ids": [[r["id"] for r in results]],
                "distances": [[r["distance"] for r in results]],
            }

    class SimplePersistentClient:
        def __init__(self, path):
            self.path = path

        def get_or_create_collection(self, name, embedding_function, metadata=None):
            return SimpleCollection(name, embedding_function)

    class SimpleChromaDB:
        PersistentClient = SimplePersistentClient
        Collection = SimpleCollection

    chromadb = SimpleChromaDB()

try:
    import pytesseract
    from PIL import Image

    HAS_OCR = True
except ImportError:
    HAS_OCR = False

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
from streamlit.runtime.uploaded_file_manager import UploadedFile

system_prompt = """
You are an AI assistant tasked with providing detailed answers based solely on the given context. Your goal is to analyze the information provided and formulate a comprehensive, well-structured response to the question.

context will be passed as "Context:"
user question will be passed as "Question:"

To answer the question:
1. Thoroughly analyze the context, identifying key information relevant to the question.
2. Organize your thoughts and plan your response to ensure a logical flow of information.
3. Formulate a detailed answer that directly addresses the question, using only the information provided in the context.
4. Ensure your answer is comprehensive, covering all relevant aspects found in the context.
5. If the context doesn't contain sufficient information to fully answer the question, state this clearly in your response.

Format your response as follows:
1. Use clear, concise language.
2. Organize your answer into paragraphs for readability.
3. Use bullet points or numbered lists where appropriate to break down complex information.
4. If relevant, include any headings or subheadings to structure your response.
5. Ensure proper grammar, punctuation, and spelling throughout your answer.

Important: Base your entire response solely on the information provided in the context. Do not include any external knowledge or assumptions not present in the given text.
"""


def process_document(uploaded_file: UploadedFile) -> list[Document]:
    temp_file = tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False)
    temp_file.write(uploaded_file.read())
    temp_file.close()

    loader = PyMuPDFLoader(temp_file.name)
    docs = loader.load()
    try:
        os.unlink(temp_file.name)
    except Exception:
        pass

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", "?", "!", " ", ""],
    )
    return text_splitter.split_documents(docs)


def extract_text_from_image(uploaded_file: UploadedFile) -> str:
    if not HAS_OCR:
        st.error(
            "OCR support requires `pytesseract` and `Pillow`. "
            "Install them with `pip install pytesseract Pillow` "
            "and ensure Tesseract OCR is installed on your system."
        )
        return ""
    image = Image.open(io.BytesIO(uploaded_file.read()))
    return pytesseract.image_to_string(image)


def chunks_from_text(text: str, doc_name: str) -> list[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", "?", "!", " ", ""],
    )
    doc = Document(page_content=text, metadata={"source": doc_name})
    return text_splitter.split_documents([doc])


def get_vector_collection() -> chromadb.Collection:
    ollama_ef = OllamaEmbeddingFunction(
        url="http://localhost:11434/api/embeddings",
        model_name="mxbai-embed-large:latest",
    )

    chroma_client = chromadb.PersistentClient(path="./demo-rag-chroma")
    return chroma_client.get_or_create_collection(
        name="rag_app",
        embedding_function=ollama_ef,
        metadata={"hnsw:space": "cosine"},
    )


def add_to_vector_collection(
    all_splits: list[Document], file_name: str, doc_group: str | None = None
):
    if doc_group is None:
        doc_group = file_name
    collection = get_vector_collection()
    documents, metadatas, ids = [], [], []

    for idx, split in enumerate(all_splits):
        documents.append(split.page_content)
        meta = dict(split.metadata)
        meta["doc_group"] = doc_group
        metadatas.append(meta)
        ids.append(f"{doc_group}_{idx}")

    collection.upsert(
        documents=documents,
        metadatas=metadatas,
        ids=ids,
    )
    st.success("Added to archive.")


def query_collection(prompt: str, n_results: int = 50):
    collection = get_vector_collection()
    results = collection.query(query_texts=[prompt], n_results=n_results)
    return results


def call_llm(context: str, prompt: str):
    response = ollama.chat(
        model="lfm2.5-thinking:latest",
        stream=True,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": f"Context: {context}, Question: {prompt}",
            },
        ],
    )
    for chunk in response:
        if chunk["done"] is False:
            yield chunk["message"]["content"]
        else:
            break


def re_rank_cross_encoders(prompt: str, documents: list[str]) -> tuple[str, list[int]]:
    relevant_text = ""
    relevant_text_ids = []

    if not documents:
        return relevant_text, relevant_text_ids

    encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    ranks = encoder_model.rank(prompt, documents, top_k=3)
    for rank in ranks:
        relevant_text += documents[rank["corpus_id"]]
        relevant_text_ids.append(rank["corpus_id"])

    return relevant_text, relevant_text_ids


def get_ingested_docs() -> dict:
    if "ingested_docs" not in st.session_state:
        st.session_state["ingested_docs"] = {}
    return st.session_state["ingested_docs"]


def get_chat_messages() -> list[dict]:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    return st.session_state["messages"]


def filter_docs_by_selected(
    all_docs: list[str],
    all_metas: list[dict],
    ingested_docs: dict,
) -> tuple[list[str], list[dict]]:
    selected_groups = {
        gid for gid, info in ingested_docs.items() if info.get("selected", True)
    }
    if not selected_groups:
        return all_docs, all_metas

    filtered_docs = []
    filtered_metas = []
    for doc, meta in zip(all_docs, all_metas):
        dg = meta.get("doc_group", "")
        if dg in selected_groups:
            filtered_docs.append(doc)
            filtered_metas.append(meta)

    return filtered_docs, filtered_metas


if __name__ == "__main__":
    st.set_page_config(
        page_title="Archive — Local Document Intelligence",
        page_icon="\U0001f4dc",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,500;0,600;0,700;1,400&family=IBM+Plex+Mono:wght@400;500&family=Lora:ital,wght@0,400;0,500;0,600;1,400&display=swap');

    .stApp { background-color: #14110f; }
    .main .block-container { padding-top: 1.5rem; max-width: 1100px; }

    h1, h2, h3, h4 {
        font-family: 'EB Garamond', serif !important;
        color: #d4a574 !important;
        letter-spacing: -0.01em;
    }

    p, li { font-family: 'Lora', serif !important; color: #d6cfc4; }

    [data-testid="stSidebar"] {
        background-color: #1c1815;
        border-right: 1px solid #2e2824;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        font-family: 'EB Garamond', serif !important;
        color: #c8963e !important;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label {
        font-family: 'Lora', serif !important;
        color: #d6cfc4;
    }

    [data-testid="stChatMessage"] {
        background-color: #1c1815;
        border: 1px solid #2e2824;
        border-radius: 2px;
        margin-bottom: 0.75rem;
    }

    [data-testid="stChatMessage"] [data-testid="stChatMessageContent"] {
        font-family: 'Lora', serif;
        color: #d6cfc4;
        line-height: 1.7;
    }

    [data-testid="stChatInput"] textarea {
        background-color: #1c1815;
        border: 1px solid #2e2824;
        border-radius: 2px;
        color: #d6cfc4;
        font-family: 'Lora', serif;
    }

    [data-testid="stChatInput"] textarea:focus {
        border-color: #c8963e;
        box-shadow: 0 0 0 1px rgba(200, 150, 62, 0.3);
    }

    .stButton > button {
        background-color: #c8963e;
        color: #14110f;
        border: none;
        border-radius: 2px;
        font-family: 'EB Garamond', serif;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        font-size: 0.8rem;
        padding: 0.5rem 1.25rem;
        transition: background-color 0.15s ease, box-shadow 0.15s ease;
    }

    .stButton > button:hover {
        background-color: #d4a44a;
        box-shadow: 0 2px 12px rgba(200, 150, 62, 0.25);
    }

    [data-testid="stFileUploader"] {
        background-color: #1c1815;
        border: 1px dashed #3a322c;
        border-radius: 2px;
    }

    [data-testid="stFileUploader"] > div {
        background-color: #1c1815;
    }

    .streamlit-expanderHeader {
        font-family: 'EB Garamond', serif !important;
        color: #c8963e !important;
        background-color: #1c1815;
        border: 1px solid #2e2824;
        border-radius: 2px;
    }

    .stTextArea textarea {
        background-color: #1c1815;
        border: 1px solid #2e2824;
        color: #d6cfc4;
        font-family: 'Lora', serif;
    }

    .stTextArea textarea:focus {
        border-color: #c8963e;
        box-shadow: 0 0 0 1px rgba(200, 150, 62, 0.3);
    }

    .stCheckbox label {
        font-family: 'Lora', serif;
        color: #9a8e7e;
    }

    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }

    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #14110f; }
    ::-webkit-scrollbar-thumb { background: #2e2824; border-radius: 2px; }
    ::-webkit-scrollbar-thumb:hover { background: #3a322c; }

    .archive-header {
        font-family: 'EB Garamond', serif;
        font-size: 2.2rem;
        font-weight: 600;
        color: #c8963e;
        margin-bottom: 0.1rem;
        letter-spacing: -0.02em;
    }

    .archive-subtitle {
        font-family: 'Lora', serif;
        font-size: 0.9rem;
        color: #7a6e5e;
        font-style: italic;
        margin-bottom: 1.5rem;
        padding-bottom: 1rem;
        border-bottom: 1px solid #2e2824;
    }

    .section-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.65rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #6b5e4e;
        margin-bottom: 0.4rem;
        margin-top: 1.2rem;
    }

    .excerpt-box {
        background-color: #1c1815;
        border: 1px solid #2e2824;
        border-radius: 2px;
        padding: 1rem 1.1rem;
        margin-bottom: 0.6rem;
    }

    .excerpt-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #c8963e;
        margin-bottom: 0.5rem;
    }

    .excerpt-text {
        font-family: 'Lora', serif;
        color: #9a8e7e;
        font-size: 0.85rem;
        line-height: 1.65;
    }

    .stSuccess {
        background-color: #2a2620;
        border: 1px solid #6b8f71;
        border-radius: 2px;
        color: #6b8f71;
        font-family: 'Lora', serif;
    }

    .stWarning {
        background-color: #2a2620;
        border: 1px solid #c8963e;
        border-radius: 2px;
        color: #d4a574;
        font-family: 'Lora', serif;
    }

    .stInfo {
        background-color: #2a2620;
        border: 1px solid #4a4035;
        border-radius: 2px;
        color: #9a8e7e;
        font-family: 'Lora', serif;
    }

    .stCaption {
        font-family: 'IBM Plex Mono', monospace;
        color: #6b5e4e;
    }

    code {
        font-family: 'IBM Plex Mono', monospace !important;
        background-color: #2a2620;
        color: #c8963e;
        padding: 0.1rem 0.3rem;
        border-radius: 2px;
        font-size: 0.85em;
    }

    [data-testid="stChatMessage"] p {
        font-family: 'Lora', serif;
        color: #d6cfc4;
        line-height: 1.7;
    }

    [data-testid="stChatMessage"] li {
        font-family: 'Lora', serif;
        color: #d6cfc4;
    }

    [data-testid="stChatMessage"] h1,
    [data-testid="stChatMessage"] h2,
    [data-testid="stChatMessage"] h3 {
        font-family: 'EB Garamond', serif;
        color: #d4a574;
    }

    [data-testid="stChatMessage"] strong {
        color: #d4a574;
    }

    [data-testid="stChatMessage"] code {
        font-family: 'IBM Plex Mono', monospace;
        background-color: #14110f;
        color: #c8963e;
    }

    [data-testid="stChatMessage"] pre {
        background-color: #14110f;
        border: 1px solid #2e2824;
        border-radius: 2px;
    }
    </style>
    """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="archive-header">Archive</div>', unsafe_allow_html=True
    )
    st.markdown(
        '<div class="archive-subtitle">A local reading room for your documents &mdash; ingest, query, discover.</div>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown(
            '<div class="section-label">Catalog</div>', unsafe_allow_html=True
        )
        st.markdown("### Document Library")

        st.markdown(
            '<div class="section-label">Add Manuscript</div>', unsafe_allow_html=True
        )
        uploaded_pdf = st.file_uploader(
            "Choose a PDF",
            type=["pdf"],
            accept_multiple_files=False,
            key="pdf_uploader",
        )
        process_pdf = st.button("Ingest", key="process_pdf_btn")

        if uploaded_pdf and process_pdf:
            normalize_name = uploaded_pdf.name.translate(
                str.maketrans({"-": "_", ".": "_", " ": "_"})
            )
            doc_group = normalize_name
            all_splits = process_document(uploaded_pdf)
            add_to_vector_collection(all_splits, normalize_name, doc_group=doc_group)
            ingested_docs = get_ingested_docs()
            ingested_docs[doc_group] = {
                "name": uploaded_pdf.name,
                "type": "PDF",
                "chunks": len(all_splits),
                "selected": True,
            }
            st.rerun()

        st.markdown(
            '<div class="section-label">Scan Images</div>', unsafe_allow_html=True
        )
        uploaded_images = st.file_uploader(
            "Choose images",
            type=["png", "jpg", "jpeg", "gif", "webp"],
            accept_multiple_files=True,
            key="image_uploader",
        )
        add_images = st.button("Extract & Add", key="add_images_btn")

        if uploaded_images and add_images:
            ingested_docs = get_ingested_docs()
            counter = 1
            for img_file in uploaded_images:
                doc_group = f"image_{counter}_{img_file.name.rsplit('.', 1)[0]}"
                text = extract_text_from_image(img_file)
                if not text.strip():
                    st.warning(f"No text found in {img_file.name}")
                    counter += 1
                    continue
                all_splits = chunks_from_text(text, doc_group)
                add_to_vector_collection(all_splits, doc_group, doc_group=doc_group)
                ingested_docs[doc_group] = {
                    "name": img_file.name,
                    "type": "Image",
                    "chunks": len(all_splits),
                    "selected": True,
                }
                counter += 1
            st.rerun()

        st.markdown(
            '<div class="section-label">Add Passage</div>', unsafe_allow_html=True
        )
        pasted_text = st.text_area(
            "Paste text below:", height=150, key="pasted_text_area"
        )
        add_text_doc = st.button("Ingest Text", key="add_text_btn")

        if add_text_doc and pasted_text.strip():
            ingested_docs = get_ingested_docs()
            doc_counter = (
                len([k for k in ingested_docs if k.startswith("pasted_doc_")]) + 1
            )
            doc_group = f"pasted_doc_{doc_counter}"
            file_name = f"pasted_doc_{doc_counter}"
            all_splits = chunks_from_text(pasted_text, doc_group)
            add_to_vector_collection(all_splits, file_name, doc_group=doc_group)
            ingested_docs[doc_group] = {
                "name": f"Pasted Text {doc_counter}",
                "type": "Text",
                "chunks": len(all_splits),
                "selected": True,
            }
            st.rerun()

        st.markdown(
            '<hr style="border-color: #2e2824; margin: 1.5rem 0;">',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="section-label">Search Scope</div>', unsafe_allow_html=True
        )
        ingested_docs = get_ingested_docs()
        if not ingested_docs:
            st.info("No documents in the archive yet.")
        else:
            for doc_id, info in list(ingested_docs.items()):
                new_sel = st.checkbox(
                    f"{'●' if info['selected'] else '○'} {info['name']} "
                    f"({info['type']}, {info['chunks']} chunks)",
                    value=info["selected"],
                    key=f"doc_sel_{doc_id}",
                )
                ingested_docs[doc_id]["selected"] = new_sel

            selected_count = sum(1 for v in ingested_docs.values() if v["selected"])
            total_count = len(ingested_docs)
            st.caption(f"{selected_count} of {total_count} documents in scope")

    messages = get_chat_messages()
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask about your documents...")

    if prompt:
        messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            results = query_collection(prompt, n_results=50)
            all_docs = results.get("documents", [[]])[0]
            all_metas = results.get("metadatas", [[]])[0]

            ingested_docs = get_ingested_docs()
            filtered_docs, filtered_metas = filter_docs_by_selected(
                all_docs, all_metas, ingested_docs
            )

            if not ingested_docs:
                st.warning("No documents in the archive. Add documents to begin.")
                response_text = "No documents have been added yet."
            elif not filtered_docs:
                st.warning(
                    "No documents match your search scope. Select different documents in the sidebar."
                )
                response_text = "No documents match your selected search scope."
            else:
                relevant_text, relevant_text_ids = re_rank_cross_encoders(
                    prompt, filtered_docs
                )
                if not relevant_text.strip():
                    st.warning("No relevant context found in the selected documents.")
                    response_text = (
                        "I couldn't find relevant information in the selected documents."
                    )
                else:
                    response_container = st.empty()
                    full_response = ""
                    for chunk in call_llm(context=relevant_text, prompt=prompt):
                        full_response += chunk
                        response_container.markdown(full_response)
                    response_text = full_response

            messages.append({"role": "assistant", "content": response_text})

        with st.expander("Source Excerpts"):
            for idx, (doc, meta) in enumerate(
                zip(filtered_docs[:10], filtered_metas[:10])
            ):
                excerpt = doc[:300]
                if len(doc) > 300:
                    excerpt += "…"
                st.markdown(
                    f'<div class="excerpt-box">'
                    f'<div class="excerpt-label">From: {meta.get("doc_group", "?")}</div>'
                    f'<div class="excerpt-text">{excerpt}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
