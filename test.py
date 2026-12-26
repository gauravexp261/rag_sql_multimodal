from pathlib import Path
from loaders import *
md_path = Path("data/billing/claim_submission_guide.md")

print("Exists:", md_path.exists())
print("File size:", md_path.stat().st_size if md_path.exists() else 0)

md_docs = load_md_elements(md_path)

print("Documents extracted:", len(md_docs))

for el in md_docs:
    if el.metadata.get("category") == "Title":
        print(el.page_content)
        print(el.metadata)
        print("----------------")