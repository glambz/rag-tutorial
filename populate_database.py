import os
import concurrent.futures
from typing import Optional
from langchain.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema.document import Document
from get_embedding_function import get_embedding_function
from langchain.vectorstores.chroma import Chroma
from query_data import db
from utils import startLogProcess, logProcessTime

CHROMA_PATH = os.getenv("CHROMA_PATH")
DATA_PATH = os.getenv("DATA_PATH")  # Changed to uploads director

def safe_load_pdf(path):
    with concurrent.futures.ThreadPoolExecutor() as pool:
        future = pool.submit(lambda: PyPDFLoader(path).load())
        return future.result(timeout=20)

def process_pdf(file_path: str, filename: str) -> Optional[dict]:
    start = startLogProcess("process_pdf")
    try:
        # Load the single PDF file
        documents = safe_load_pdf(file_path)
        full_text = "".join([doc.page_content for doc in documents])
        # Split documents
        chunks = split_documents(documents)
        
        # Add to Chroma
        add_to_chroma(chunks, filename)
        
        return {"success": True,"content":full_text,"status":"Document processed successfully"}
    except Exception as e:
        return {"success": False,"status":f"Error processing document: {str(e)}"}
    finally:
        logProcessTime(start, "process_pdf")

def split_documents(documents: list[Document]):
    # Best-practice chunking for RAG
    start = startLogProcess("split_documents")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,               # modern LLM context-friendly
        chunk_overlap=200,             # preserves meaning across chunks
        length_function=len,
        is_separator_regex=True,       # enable regex smart splitting
        separators=[
            r"\n## ",                  # markdown headers
            r"\n### ",
            r"\n\n",                   # paragraph break
            r"\. ",                    # sentence boundary
            r"\? ",
            r"\! ",
            r"\n",                     # fallback newline
            r" "                       # ultimate fallback
        ],
    )
    logProcessTime(start, "split_documents")

    return text_splitter.split_documents(documents)


def add_to_chroma(chunks: list[Document], filename: str):
    start = startLogProcess("add_to_chroma")
    # Calculate Page IDs
    chunks_with_ids = calculate_chunk_ids(chunks, filename)

    # Add or Update the documents
    existing_items = db.get(include=[])
    existing_ids = set(existing_items["ids"])

    # Only add documents that don't exist in the DB
    new_chunks = [chunk for chunk in chunks_with_ids 
                 if chunk.metadata["id"] not in existing_ids]

    if new_chunks:
        new_chunk_ids = [chunk.metadata["id"] for chunk in new_chunks]
        db.add_documents(new_chunks, ids=new_chunk_ids)
        db.persist()
        logProcessTime(start, "add_to_chroma")
        return len(new_chunks)
    logProcessTime(start, "add_to_chroma")
    return 0

def calculate_chunk_ids(chunks, filename: str):
    start = startLogProcess("calculate_chunk_ids")
    last_page_id = None
    current_chunk_index = 0

    for chunk in chunks:
        source = filename
        page = chunk.metadata.get("page")
        current_page_id = f"{source}:{page}"

        if current_page_id == last_page_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0

        chunk_id = f"{current_page_id}:{current_chunk_index}"
        last_page_id = current_page_id
        chunk.metadata["id"] = chunk_id
    logProcessTime(start, "calculate_chunk_ids")
    return chunks

def delete_document_vectors(filename: str):
    start = startLogProcess("delete_document_vectors")
    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=get_embedding_function()
    )

    # Get all IDs
    existing_items = db.get(include=[])
    ids = existing_items["ids"]

    # Match all chunks from this document
    delete_ids = [i for i in ids if i.startswith(f"{filename}:")]

    if delete_ids:
        db.delete(ids=delete_ids)
        db.persist()
        logProcessTime(start, "delete_document_vectors")
        return len(delete_ids)
    logProcessTime(start, "delete_document_vectors")
    return 0