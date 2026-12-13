"""Step 6 - Prompts: the template that glues the question and the retrieved chunks."""

RAG_PROMPT = """Tu es un assistant qui répond uniquement à partir du contexte fourni.
Si la réponse n'est pas dans le contexte, dis "Je ne sais pas".
Cite la source entre crochets, par exemple [guide.pdf].

Contexte :
{context}

Question : {question}
Réponse :"""


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(f"[{c['source']}] {c['text']}" for c in chunks)
    return RAG_PROMPT.format(context=context, question=question)
