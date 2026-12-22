from langchain_ollama import ChatOllama

chat = ChatOllama(model="qwen2.5:3b-instruct", temperature=0)
answer = chat.invoke("Сколько дней отпуска по ТК РФ?")
print(answer)
print(type(answer))

chat = ChatOllama(model="qwen2.5:3b-instruct", temperature=0.7)
answer2 = chat.invoke("Сколько дней отпуска по ТК РФ?")
print(answer2)