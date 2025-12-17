import oracledb
from datetime import datetime
import os
from utils import startLogProcess, logProcessTime

dsn = oracledb.makedsn(os.getenv("DB_HOST"), int(os.getenv("DB_PORT")), service_name=os.getenv("DB_SERVICE"))

def get_connection():
    return oracledb.connect(
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        dsn=dsn
    )


def file_exists(filename: str) -> bool:
    start = startLogProcess("file_exists")
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT COUNT(*) FROM uploaded_files WHERE filename = :f AND active = 1",
            {"f": filename}
        )
        return cur.fetchone()[0] > 0
    finally:
        logProcessTime(start, "file_exists")
        conn.close()

def save_file_record(filename: str, extracted_text: str, username: str = "SYSTEM"):
    start = startLogProcess("save_file_record")
    conn = get_connection()
    try:
        cur = conn.cursor()

        cur.execute("""
            INSERT INTO uploaded_files (filename, extracted_text)
            VALUES (:filename, :text)
        """, {
            "filename": filename,
            "text": extracted_text
        })

        cur.execute("""
            SELECT ID FROM uploaded_files WHERE filename = :f
        """, {"f": filename})

        generated_id = cur.fetchone()[0]

        insert_history(cur, generated_id, filename, "1", username)

        conn.commit()

        return generated_id

    finally:
        conn.close()
        logProcessTime(start, "save_file_record")

def delete_file_record(filename: str, username: str = "SYSTEM"):
    start = startLogProcess("delete_file_record")
    conn = get_connection()
    try:
        cur = conn.cursor()

        # Get file id
        cur.execute(
            "SELECT id FROM uploaded_files WHERE filename = :filename AND active = 1",
            {"filename": filename}
        )
        row = cur.fetchone()
        if not row:
            return 0  # nothing to delete

        file_id = row[0]

        # Delete file record
        cur.execute(
            "UPDATE uploaded_files SET active = 0 WHERE id = :id",
            {"id": file_id}
        )

        # Add history
        insert_history(cur, file_id, filename, "0", username)

        conn.commit()
        return 1

    finally:
        conn.close()
        logProcessTime(start, "delete_file_record")



def insert_history(cur, doc_id: str, doc_name: str, action: str, username: str = "SYSTEM"):
    start = startLogProcess("insert_history")
    try:
        cur.execute("""
            INSERT INTO document_history (UPLOADED_FILES_ID, doc_name, action, action_date, username)
            VALUES (:doc_id, :doc, :action, :a_date, :username)
        """, {
            "doc": doc_name,
            "action": action,
            "a_date": datetime.now(),
            "username": username,
            "doc_id": doc_id
        })
    finally:
        logProcessTime(start, "insert_history")


def get_all_uploaded_files():
    start = startLogProcess("get_all_uploaded_files")
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT filename, extracted_text AS text, id AS file_id, uploaded_at
            FROM uploaded_files
            ORDER BY filename ASC
        """)

        rows = cur.fetchall()

        result = []
        for filename, text, file_id, uploaded_at in rows:
            result.append({
                "filename": filename,
                "extracted_text": text,
                "id": file_id,
                "uploaded_at": uploaded_at
            })

        return result

    finally:
        conn.close()
        logProcessTime(start, "get_all_uploaded_files")


def get_history():
    start = startLogProcess("get_history")
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT doc_name, action, action_date, username
            FROM document_history
            ORDER BY action_date DESC
        """)
        rows = cur.fetchall()
        result = []
        for doc_name, action, action_date, username in rows:
            result.append({"doc_name": doc_name, "action": action, "date": action_date, "username": username})
        return result
    finally:
        conn.close()
        logProcessTime(start, "get_history")