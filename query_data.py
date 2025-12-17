from functools import lru_cache
from langchain.prompts import ChatPromptTemplate
from langchain_community.llms.ollama import Ollama
import argparse
import os

from langchain_community.vectorstores import Chroma

from get_embedding_function import get_embedding_function
from utils import logProcessTime, startLogProcess

CHROMA_PATH = os.getenv("CHROMA_PATH")
PROMPT_TEMPLATE = """
Answer the question concisely based only on the following context:
{context}
---
Answer the question based on the above context and answer with no related information found then add a question recommendation based on the above context, question:
{question}
"""
embed = get_embedding_function()
db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embed)
@lru_cache(maxsize=1)
def get_model():
    return Ollama(
        model="mistral",
        temperature=0.1,  # Lower temperature for faster, more focused responses
    )

@lru_cache(maxsize=100)  # Cache recent query results
def query_rag(query_text: str):
    start_query = startLogProcess("query_rag")
    model = get_model()
    start = startLogProcess("Similarity search")
    # Reduce the number of results and use simpler search
    results = db.similarity_search(
        query_text,
        k=5  # Reduced from 5 to 3 for faster processing
    )
    logProcessTime(start, "Similarity search")
    # Limit context size
    context_text = "\n\n---\n\n".join(
        [doc.page_content for doc in results]  # Limit each document to 300 chars
    )
    print("retrieved docs:")
    for doc in results:
        print(doc.metadata["id"])

    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE).format(
        context=context_text,
        question=query_text
    )
    start = startLogProcess("Prompt invoke")
    response_text = model.invoke(prompt)
    logProcessTime(start, "Prompt invoke")
    # Simplified response formatting
    sources = [doc.metadata.get("id", None) for doc in results]
    logProcessTime(start_query, "query_rag")
    
    return response_text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_rag(args.query_text)

if __name__ == "__main__":
    main()