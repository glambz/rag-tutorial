import sys
import os
from dotenv import load_dotenv
from typing import Optional

load_dotenv()

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import startLogProcess, logProcessTime, logRequestIn, logResponseOut
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from query_data import query_rag
from populate_database import process_pdf, DATA_PATH, delete_document_vectors
from oracle_db import get_history, delete_file_record, file_exists, save_file_record, get_all_uploaded_files
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import shutil

app = FastAPI(title="RAG Query API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],   # "*" or ["http://localhost:5173"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Response(BaseModel):
    status: str
    statusCode: str
    message: str
    data: dict

class QueryRequest():
    message: str = Form(...)
    file : UploadFile = File(...)

class UploadHistoryResponse(BaseModel):
    filename: str
    extracted_text: str

class DeleteRequest(BaseModel):
    filename: str
    user: str

@app.post("/query")
async def query_endpoint(message: str = Form(...),
    file : Optional[UploadFile] = File(None)):
    response = None
    start = startLogProcess("query_endpoint")
    logRequestIn("query_endpoint", {"message": message, "file": file})
    try:
        allowed_ext = [".pdf", ".jpg", ".jpeg", ".png", ".gif", ".webp"]
        if file is not None:
            filename = file.filename.lower()
            if not any(filename.endswith(ext) for ext in allowed_ext):
                raise HTTPException(
                    status_code=400,
                    detail="File must be PDF or image"
                )
            # OPTIONAL: Save the file if needed
            # If not needed, delete this block
            temp_path = os.path.join(DATA_PATH, "query_upload_" + filename)
            with open(temp_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            #add file usage later on *important*
            response = {
                "status": "success",
                "statusCode": "000",
                "message": query_rag(message),
                "data":None
            }
        else:
            # Use the message as query
            response = {
                "status": "success",
                "statusCode": "000",
                "message": query_rag(message),
                "data": None
            }
        return JSONResponse(content=response, status_code=200)
    except Exception as e:
        response = {
            "status": "failed",
            "statusCode": "001",
            "message": str(e),
            "data": None
        }
        return JSONResponse(content=response, status_code=500)
    finally:
        logResponseOut("query_endpoint", response)
        logProcessTime(start, "query_endpoint")

@app.post("/upload-pdf")
async def upload_pdf(
    files: list[UploadFile] = File(...),
    user: str = Form(...)):
    response = None
    start = startLogProcess("upload_pdf")
    logRequestIn("upload_pdf", {"files": files, "user": user})
    results = []
    has_error = False

    for file in files:
        file_path = None
        try:
            # Validate extension
            if not file.filename.lower().endswith(".pdf"):
                raise Exception(f"{file.filename} is not a PDF file")

            filename = file.filename

            # Duplicate check
            if file_exists(filename):
                results.append({
                    "filename": filename,
                    "status": "already uploaded previously"
                })
                continue

            # Save temp
            os.makedirs(DATA_PATH, exist_ok=True)
            file_path = os.path.join(DATA_PATH, filename)
            print(filename)
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            # Process
            result = process_pdf(file_path, filename)

            if result["success"]:
                save_file_record(filename, result["content"], user or None)
                results.append({
                    "filename": filename,
                    "status": result["status"]
                })
            else:
                has_error = True
                results.append({
                    "filename": filename,
                    "status": result["status"]
                })

        except Exception as e:
            has_error = True
            results.append({
                "filename": file.filename,
                "status": str(e)
            })

        finally:
            if file_path and os.path.exists(file_path):
                os.remove(file_path)

    # If any file failed → return 500
    if has_error:
        response = {
            "status": "failed",
            "statusCode": "001",
            "message": "upload pdf files failed",
            "data": results
        }
        logResponseOut("upload_pdf", response)
        logProcessTime(start, "upload_pdf")
        return JSONResponse(
            status_code=500,
            content=response
        )

    # All OK
    response = {
        "status": "success",
        "statusCode": "000",
        "message": "upload pdf files successfully",
        "data": results
    }
    logResponseOut("upload_pdf", response)
    logProcessTime(start, "upload_pdf")
    return JSONResponse(
        status_code=200,
        content={
            "message": "PDF files uploaded and processed successfully",
            "files": results
        }
    )


@app.get("/upload-history")
async def upload_history():
    response = None
    start=startLogProcess("get_upload_history")
    try:
        results = get_all_uploaded_files()
        response = {
            "status": "success",
            "statusCode": "000",
            "message": "get all uploaded files successfully",
            "data": {"count": len(results),"data": results},
        }
        logResponseOut("get_upload_history", response)
        return JSONResponse(
            content=response,
            status_code=200
        )
    except Exception as e:
        response = {
            "status": "failed",
            "statusCode": "001",
            "message": str(e),
            "data": None
        }
        return JSONResponse(
            content=response,
            status_code=500
        )
    finally:
        logResponseOut("get_upload_history", response)
        logProcessTime(start, "get_upload_history")

@app.delete("/delete-document")
async def delete_document(request: DeleteRequest):
    response = None
    start = startLogProcess("delete_document")
    logRequestIn("delete_document", {"request": request})
    try:
        if not file_exists(request.filename):
            raise HTTPException(status_code=404, detail="Document not found")

        # Delete vectors from Chroma
        deleted_count = delete_document_vectors(request.filename)

        # Delete DB record + history
        delete_file_record(request.filename, username="SYSTEM")

        response = {
            "status": "success",
            "statusCode": "000",
            "message": "document deleted successfully",
            "data": {
                "filename": request.filename,
                "deleted_vectors": deleted_count
            }
        }

        return JSONResponse(
            content=response,
            status_code=200
        )

    except Exception as e:
        response = {
            "status": "failed",
            "statusCode": "001",
            "message": str(e),
            "data": None
        }
        return JSONResponse(
            content=response,
            status_code=500
        )
    finally:
        logResponseOut("delete_document", response)
        logProcessTime(start, "delete_document")

@app.get("/document-history")
async def document_history():
    response = None
    start=startLogProcess("get_document_history")
    history = get_all_uploaded_files()
    response = {
        "status": "success",
        "statusCode": "000",
        "message": "document history fetched successfully",
        "data": {"count": len(history),"data": history},
    }
    try:
        return JSONResponse(content=response, status_code=200)
    except Exception as e:
        response = {
            "status": "failed",
            "statusCode": "001",
            "message": str(e),
            "data": None
        }
        return JSONResponse(content=response, status_code=500)
    finally:
        logResponseOut("get_document_history", response)
        logProcessTime(start, "document_history")

@app.get("/documents")
async def documents():
    response = None
    start=startLogProcess("get_documents")
    try:
        results = get_all_uploaded_files()
        response = {
            "status":"success",
            "statusCode": 000,
            "message": "Documents fetched successfully",
            "data":{"data":results, "data_count":len(results)}
        }
        return JSONResponse(content=response, status_code=200)
    except Exception as e:
        response = {
            "status":"failed",
            "statusCode":"001",
            "message": str(e),
            "data": None
        }
        return JSONResponse(content=response, status_code=500)
    finally:
        logResponseOut("get_documents", response)
        logProcessTime(start, "get_documents")

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)