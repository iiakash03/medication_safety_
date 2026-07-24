
import json
from pathlib import Path

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS

EMBED_MODEL="sentence-transformers/all-MiniLM-L6-v2"
INDEX_DIR="vectorstore/faiss_index"


def load_documents():
    path=Path("data")/"drug_labels.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Please run fetch_fda_labels.py first.")
    with open(path,"r") as f:
        data=json.load(f)
    documents=[]
    for record in data:
        # Support both normalized records and raw FDA label payloads.
        openfda=record.get("openfda", {}) if isinstance(record, dict) else {}
        generic_names=openfda.get("generic_name") or []
        brand_names=openfda.get("brand_name") or []

        drug=record.get("drug") or (generic_names[0] if generic_names else "Unknown")
        section=record.get("section") or "General"
        source=record.get("source") or record.get("id") or "fda_label"
        url=record.get("url") or record.get("set_id") or "N/A"

        content=record.get("content")
        if not content:
            # If this is raw FDA data, compose a concise fallback body from common fields.
            fallback_fields=[
                record.get("boxed_warning", []),
                record.get("indications_and_usage", []),
                record.get("warnings_and_cautions", []),
                record.get("adverse_reactions", []),
            ]
            content_parts=[]
            for field in fallback_fields:
                if isinstance(field, list):
                    content_parts.extend([str(item) for item in field if item])
                elif field:
                    content_parts.append(str(field))
            content="\n\n".join(content_parts) if content_parts else "No content available"

        brand_names_text=record.get("brand_names")
        if not brand_names_text:
            if isinstance(brand_names, list) and brand_names:
                brand_names_text=", ".join(brand_names)
            else:
                brand_names_text="N/A"

        text=(
            f"Drug: {drug}\n"
            f"Brand names: {brand_names_text}\n"
            f"Section: {section}\n"
            f"Content: {content}\n"
        )

        documents.append(
            Document(
                page_content=text, metadata={
                    "drug": drug,
                    "section": section,
                    "source": source,
                    "url": url,
                }))
    return documents


def main():
    documents=load_documents()
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    docs=text_splitter.split_documents(documents)

    print(f"Loaded {len(documents)} documents and split into {len(docs)} chunks.")
    embeddings=HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    print(f"Using embedding model: {EMBED_MODEL}")
    vectorstore=FAISS.from_documents(docs, embeddings)
    print(f"Vector store created with {vectorstore.index.ntotal} vectors.")

    index_path=Path(INDEX_DIR)
    index_path.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_path))
    print(f"Vector store saved to {index_path}")


if __name__=="__main__":
    main()