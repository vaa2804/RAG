import os
from datetime import datetime
from pathlib import Path
from langchain_mineru import MinerULoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_postgres import PGEngine, PGVectorStore
from langchain_ollama import OllamaEmbeddings

import fitz  # PyMuPDF


CONNECTION_STRING = "postgresql+psycopg://myuser:mypassword@localhost:5432/mydatabase"
SOURCE_PATH = '../Docs/'
OUTPUT_PATH = '../OllamaProcessed/'
DATA_SOURCE = 'arxiv.org'
TABLE_NAME = 'ollama_documents'

# Инициализация модели
embeddings_model = OllamaEmbeddings(
    model = "nomic-embed-text-v2-moe",
    base_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    )


def get_page_count(pdf_path: str) -> int:
    try:
        with fitz.open(pdf_path) as doc:
            return len(doc)
    except Exception as e:
        print(f"Ошибка при чтении PDF: {e}")
        return 0



def process_document(file_name,engine):
    input_path = Path(SOURCE_PATH, file_name)
    print("input_path ", input_path)
    store = PGVectorStore.create_sync(
        engine=engine,
        table_name = TABLE_NAME,
        embedding_service=embeddings_model
    )
    print("Store created ", store)
    total_pages = get_page_count(str(input_path))
    print(f"Количество страниц: {total_pages}")
    all_text = ""
    for i in range(1, total_pages+1,20) :
        start_page = i
        end_page = min(i+19, total_pages)
        m_loader = MinerULoader(
            source=str(input_path),
            mode="flash",  # Быстрый режим, не требует токена (до 10MB)
            formula=True,  # Включаем распознавание формул!
            table=True,  # Включаем распознавание таблиц!
            pages=f"{start_page}-{end_page}"
        )
        docs = m_loader.load()
        all_text+=docs[0].page_content
        print("Docs ", type(docs), " len Docs ", len(docs))
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=0)
    texts = text_splitter.split_text(all_text)
    documents = []
    now = str(datetime.now())
    for i, text in enumerate(texts, start=1):
        document = Document(
            page_content=text,
            metadata={"source": DATA_SOURCE, "file": file.name, "date": now,  "chunk": i}
        )
        documents.append(document)
    store.add_documents(documents = documents)

    output_path = Path(OUTPUT_PATH, file_name)
    print("output_path ", output_path)
    with open(output_path, "wb") as f:
        f.write(all_text.encode("utf-8"))

if __name__ == '__main__':
    engine = PGEngine.from_connection_string(url=CONNECTION_STRING)
    try:
        engine.init_vectorstore_table(table_name = TABLE_NAME,
                                      vector_size = 768,
                                      overwrite_existing = False
                                      )

        print("Подключение успешно")
    except Exception as e:
        print(f"Ошибка подключения {e}")

    current_dir = Path(SOURCE_PATH)
    # Все элементы
    for file in current_dir.glob('*'):
        if file.is_file():
            print(f"Файл: {file.name}")
            proc_path = Path(OUTPUT_PATH, file.name)
            print(proc_path)
            # Выполняем запрос
            if not proc_path.exists() :
                process_document(file.name, engine)
