"""Phi-3.5 mini served by Ollama. One-time setup from the repo root:
    ollama create phi35-local -f Modelfile
"""
from langchain_ollama import ChatOllama

MODEL_NAME = "phi35-local"


def build_llm(**overrides):
    params = {
        "model": MODEL_NAME,
        "num_ctx": 4096,  # fits the retriever's 5 x 1000-char chunks; model max is 128k
        "num_predict": 512,
        "temperature": 0.0,  # repeatable output for evals
        "validate_model_on_init": True,  # clear error if the server or model is missing
    }
    return ChatOllama(**(params | overrides))


# TRY IT
if __name__ == "__main__":

    llm = build_llm()

    reply = llm.invoke("what is ollama and how can use it.")
    print(reply.content)
    assert "4" in reply.content, "model loaded but gave a wrong answer"

    reply = llm.invoke("In two sentences, what is regression testing?")
    print(reply.content)
    print(reply.response_metadata)
