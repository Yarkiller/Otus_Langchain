import time

from rag_chain import chain

questions = ["Сколько календарных дней отпуска положено сотруднику?",
             "Есть ли в компании программа лояльности для сотрудников?",
             "Какие суточные в командировке по России?"]

# Прогрев: первый invoke загружает модель в VRAM — в замеры не включаем
chain.invoke("Прогрев.")

for question in questions:
    t0 = time.perf_counter()
    answer = chain.invoke(question)
    latency = time.perf_counter() - t0
    print(question, answer, f"[латентность: {latency:.1f} с]", sep=":\n")
    print("-"*100)