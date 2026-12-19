"""STEP 1 - run this once (it is slow).

Reads every pdf/md file -> captions images -> makes page documents
-> stores them in Qdrant -> saves a copy for the keyword (BM25) search.

Run:  uv run python ingest.py
"""
import base64
import mimetypes
import pickle
import shutil
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from config import COLLECTION_ACCESS, FOLDER_TO_COLLECTION, SUPPORTED_EXTENSIONS, SQL, SQL_ALLOWED_ROLES
from loaders import *
from models import *
from page_builder import *

# For a quick test set this to 1 (reads only 1 file per folder). None = read all.
MAX_FILES_PER_FOLDER = None

IMAGE_DIR = Path("images")
DOCS_PICKLE = Path("docs_by_collection.pkl")
VECTOR_SIZE = 768  # size of embeddinggemma vectors

CAPTION_PROMPT = """You are a document analysis assistant.
Describe images extracted from documents: the image type (chart, table,
diagram...), all visible text and labels, important values and trends.
Be specific and thorough."""


# ---------- image captioning ----------
def caption_image(image_path: Path) -> str:
    b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    mime = mimetypes.guess_type(image_path)[0] or "image/jpeg"
    messages = [
        SystemMessage(content=CAPTION_PROMPT),
        HumanMessage(content=[
            {"type": "text", "text": "Describe this image extracted from a document."},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]),
    ]
    return vlm.invoke(messages).content


def add_captions(elements, pdf_name):
    """For every Image/Table element, caption its picture and add the caption to the text."""
    folder = IMAGE_DIR / Path(pdf_name).stem
    folder.mkdir(parents=True, exist_ok=True)
    count = 0

    for el in elements:
        if el.metadata.get("category") not in ("Image", "Table"):
            continue
        image_path = el.metadata.get("image_path")
        if not image_path or not Path(image_path).exists():
            continue

        count += 1
        saved = folder / f"image_{count}{Path(image_path).suffix or '.jpg'}"
        shutil.copy2(image_path, saved)

        try:
            caption = caption_image(saved)
        except Exception as e:
            print(f"   caption failed for {saved.name}: {e}")
            continue

        el.page_content += "\n\nImage description:\n" + caption
        el.metadata["saved_image_path"] = str(saved)
    return elements


# ---------- read one file ----------
def load_file(path: Path, collection: str):
    roles = COLLECTION_ACCESS[collection]

    # your loaders.py reads both pdf and md
    elements = load_elements(path)

    # only PDFs have extracted images to caption
    if path.suffix.lower() == ".pdf":
        elements = add_captions(elements, path.name)

    return elements_to_section_documents(elements, path.name, collection, roles)



# ---------- read every folder ----------
def ingest_all_files():
    docs_by_collection = {name: [] for name in COLLECTION_ACCESS}

    for folder, collection in FOLDER_TO_COLLECTION.items():
        print(f"\nFolder: {folder}  ->  collection: {collection}")

        files = sorted(
            f for f in folder.rglob("*")
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if MAX_FILES_PER_FOLDER:
            files = files[:MAX_FILES_PER_FOLDER]

        for path in files:
            print(f" reading {path.name} ...")
            try:
                docs = load_file(path, collection)
            except Exception as e:
                print(f"   FAILED: {e}")
                continue
            docs_by_collection[collection].extend(docs)
            print(f"   {len(docs)} documents")

    return docs_by_collection


# ---------- store in Qdrant ----------
def store_in_qdrant(docs_by_collection):
    client = QdrantClient(path="./Qdrant_db")

    for name, docs in docs_by_collection.items():
        if name == SQL:
            continue
        if not docs:
            print(f"skip {name}: no documents")
            continue

        # start fresh so re-running does not create duplicates
        if client.collection_exists(name):
            client.delete_collection(name)
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )

        store = QdrantVectorStore(client=client, collection_name=name, embedding=embeddings)
        store.add_documents(docs)
        print(f"{name}: {len(docs)} documents stored")

    client.close()  # frees the lock so ask.py can open it


if __name__ == "__main__":
    docs_by_collection = ingest_all_files()

    print("\nSummary")
    for name, docs in docs_by_collection.items():
        print(f"  {name}: {len(docs)} documents")

    store_in_qdrant(docs_by_collection)

    with open(DOCS_PICKLE, "wb") as f:
        pickle.dump(docs_by_collection, f)
    print("\nDone. Now run: uv run python ask.py")