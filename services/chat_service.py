def generate_answer(rag_chain, question):

    output = rag_chain.invoke(question)

    if "Answer:" in output:
        return output.split("Answer:")[1].strip()

    return output.strip()
