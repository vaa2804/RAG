from pathlib import Path
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from settings import settings
from langchain_postgres import PGEngine, PGVectorStore
from langchain_core.retrievers import BaseRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

DOCUMENT_STORE = ""
DOCUMENT_PATH = "../Processed/"
# инициализация соединения
CONNECTION_STRING = "postgresql+psycopg://myuser:mypassword@localhost:5432/mydatabase"
engine = PGEngine.from_connection_string(url = CONNECTION_STRING)

# Инициализация модели
embeddings_model = OpenAIEmbeddings(
    api_key=settings.PROXY_API_KEY,
    base_url=settings.OPENAI_BASE_URL,
)


def load_document(file_name):
    input_path = Path(DOCUMENT_PATH, file_name)
    print("input_path ", input_path)
    with open(input_path, "r",encoding = "utf-8") as f:
        content = f.read()
    return content

class ParentDocumentRetriever(BaseRetriever):
    """Ретривер, который ищет по фрагментам, но возвращает целые документы (список имён файлов документов)."""
    def __init__(self,find_count, vectorstore):
        super().__init__()
        self._find_count = find_count
        self._vectorstore = vectorstore

    def _get_relevant_documents(self, query : str):
        # 1. Ищем релевантные ФРАГМЕНТЫ (дочерние документы) через векторный поиск
        results = self._vectorstore.similarity_search(query, self._find_count)
        parents = set()
        documents = []
        for item in results:
            if len(parents) < 2 :
                parents.add(item.metadata['file'])
        for parent in parents:
            doc = load_document(parent)
            document = Document(
                page_content = doc,
                metadata={"file": parent}
            )
            documents.append(document)


        return documents

# Промпт с контекстом
PROMPT_TEMPLATE = """Ты — помощник по работе с документами компании.
Отвечай на вопрос ТОЛЬКО на основе предоставленного контекста. Укажи источники информации.
Если информации недостаточно — так и скажи, не придумывай.

Контекст:
{context}

Вопрос: {question}

Ответ:"""

PROMPT_TEMPLATE_FAIL = """Ты — помощник по работе с документами компании.
Отвечай на вопрос как можешь.


Контекст:
{context}

Вопрос: {question}

Ответ:"""

prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
llm = ChatOpenAI(
    model="gpt-5.2",
    api_key=settings.PROXY_API_KEY,
    temperature=0.1,
    max_retries=2,
    base_url="https://api.proxyapi.ru/openai/v1"
)


def format_docs(docs):
    return "\n\n---\n\n".join(
        f"[Источник: {d.metadata.get('file')}]\n{d.page_content}"
        for d in docs
    )


def ask(question: str) -> str:
    return rag_chain.invoke(question)


if __name__ == '__main__':
    store = PGVectorStore.create_sync(
        engine=engine,
        table_name="documents",
        embedding_service=embeddings_model
    )
    retriever = ParentDocumentRetriever(3,store)
    # LCEL-цепочка
    rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )
    print("Начинаем диалог. Введите запрос. Для прекращения нажмите  Ctrl+D")
    while True :
        try :
            question = input()
            answer = ask(question)
            print(answer)
        except EOFError:
            print("Диалог завершён")
            break
        except KeyboardInterrupt:
            print("Ввод прерван")
            break

