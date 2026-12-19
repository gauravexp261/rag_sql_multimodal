import os
 
import pytesseract
from dotenv import load_dotenv
import unstructured_pytesseract.pytesseract as unstructured_tesseract
from langchain_ollama import ChatOllama, OllamaEmbeddings
 
load_dotenv()
 
# --- Tesseract (OCR used by Unstructured hi_res) ---
TESSERACT_DIR = r"C:\Program Files\Tesseract-OCR"
os.environ["PATH"] = TESSERACT_DIR + os.pathsep + os.environ["PATH"]
pytesseract.pytesseract.tesseract_cmd = TESSERACT_DIR + r"\tesseract.exe"
unstructured_tesseract.tesseract_cmd = (
    TESSERACT_DIR + r"\tesseract.exe"
)
# import shutil

# print("Tesseract PATH:", shutil.which("tesseract"))
# print("Tesseract exists:", os.path.exists(
#     TESSERACT_DIR + r"\tesseract.exe"
# ))

 
# --- Ollama models (make sure all 3 are pulled: `ollama pull <name>`) ---
embeddings = OllamaEmbeddings(model="embeddinggemma")      # text -> vector
llm = ChatOllama(model="gemma4:latest",
    num_predict=-1,     # no output cap (a small value like 256 or 512 cuts answers off)
    num_ctx=8192,       # context window
    temperature=0)     # writes the answer
vlm = ChatOllama(model="qwen2.5vl:7b", temperature=0)      # describes images
 