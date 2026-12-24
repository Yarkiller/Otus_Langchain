from rag_chain import chain

questions = ["Сколько календарных дней отпуска положено сотруднику?",
             "Есть ли в компании программа лояльности для сотрудников?",
             "Какие суточные в командировке по России?"]
for question in questions:
    answer = chain.invoke(question)
    print (question, answer, sep=":\n")
    print ("-"*100)