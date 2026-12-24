from langchain_core.runnables import RunnablePassthrough

from config import *
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


SYSTEM_PROMPT = """Ты корпоративный ассистент компании „ТехноПром".
    Отвечай на вопрос пользователя ТОЛЬКО на основе предоставленного контекста.
    Если ответа в контексте нет — скажи, что не знаешь. Отвечай по-русски.
     В ответе укажи источник и страницу.
    Контекст:
    {context}"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}")
])

def format_docs(docs):
    parts = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", 0)
        parts.append(f"Источник - {src}, страница {int(page) + 1}; {d.page_content}")
    return "\n\n---\n\n".join(parts)

embedder = OllamaEmbeddings(model=EMBER_MODEL)
chroma =Chroma(persist_directory=CHROMA_DIR, embedding_function=embedder)
llm = ChatOllama(model="qwen2.5:3b-instruct", temperature=0)


retriever = chroma.as_retriever(search_kwargs={"k": TOP_K})

chain = ({"context": retriever | format_docs, "question": RunnablePassthrough()}
         | prompt | llm | StrOutputParser())
