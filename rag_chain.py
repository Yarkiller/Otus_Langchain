from config import *
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


SYSTEM_PROMPT = """Ты корпоративный ассистент компании „ТехноПром".
    Отвечай на вопрос пользователя ТОЛЬКО на основе предоставленного контекста.
    Если ответа в контексте нет — скажи, что не знаешь. Отвечай по-русски
    Контекст:
    {context}"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}")
])

embedder = OllamaEmbeddings(model=EMBER_MODEL)
chroma =Chroma(persist_directory=CHROMA_DIR, embedding_function=embedder)
chat = ChatOllama(model="qwen2.5:3b-instruct", temperature=0)


retriever = chroma.as_retriever(search_kwargs={"k": 3})

chain = prompt | chat | StrOutputParser()

questions = ["Сколько календарных дней отпуска положено сотруднику?",
        "Есть ли в компании программа лояльности для сотрудников?",
        "Какие суточные в командировке по России?"]
for question in questions:
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    answer = chain.invoke({"question":question, "context": context})
    print (question, answer, sep=":\n")
    print ("-"*100)