import os

from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain_groq import ChatGroq

load_dotenv()

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

INDEX_DIR = "vectorstore/faiss_index"
ALLOW_DANGEROUS_DESERIALIZATION = os.getenv("ALLOW_DANGEROUS_DESERIALIZATION", "true").strip().lower() == "true"

SYSTEM_PROMPT = """You are a helpful assistant that answers questions about drugs based on the FDA drug label data.

STRICT RULES:
- Only answer questions based on the FDA drug label data.
- If the answer is not in the FDA drug label data, respond with "I don't know."
- Do not provide any medical advice or recommendations.
-never say a medicine is totally safe or unsafe, always refer to the FDA drug label data for safety information.
- Always provide the source of the information you provide, including the section of the FDA drug label data where the information was found.
- End every answer with a disclaimer: "This information is for informational purposes only and should not be used as a substitute for professional medical advice. Always consult a qualified healthcare provider for any questions regarding medication safety."


"""

_retriever = None

def get_retriever():
    global _retriever
    if _retriever is None:
        embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
        if not ALLOW_DANGEROUS_DESERIALIZATION:
            raise RuntimeError(
                "FAISS index loading requires pickle deserialization. Set "
                "ALLOW_DANGEROUS_DESERIALIZATION=true only for trusted local index files."
            )
        vectorstore = FAISS.load_local(
            INDEX_DIR,
            embeddings,
            allow_dangerous_deserialization=ALLOW_DANGEROUS_DESERIALIZATION,
        )
        _retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    return _retriever

def build_context(docs):
    parts=[]
    for d in docs:
        parts.append(f"Section: {d.metadata.get('section', 'Unknown')}\nContent: {d.page_content}")
    return "\n\n".join(parts)

def answer_query(query, chat_history: str=""):
    _retriever=get_retriever()
    docs=_retriever.invoke(query)

    if not docs:
        return {"answer": "I don't know.", "sources": []}
    
    context=build_context(docs)

    model_name=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    llm=ChatGroq(model_name=model_name, temperature=0.0)

    prompt=f"""{SYSTEM_PROMPT}

Previous conversation (for follow up questions):
{chat_history if chat_history else "None"}
Context from FDA drug label data:
{context}
Question: {query}

Answer in this format:
-Short answer
-Explaination from the source
-safety note
-sources used
"""
    
    response=llm.invoke(prompt)
    answer_text = response.content if hasattr(response, "content") else str(response)

    sources=[
        {
            "drug": d.metadata.get("drug", "Unknown"),
            "section": d.metadata.get("section", "Unknown"),
            "source": d.metadata.get("source", "Unknown"),
            "url": d.metadata.get("url", "Unknown")
        }
        for d in docs
    ]

    return {"answer": answer_text, "sources": sources}

if __name__=="__main__":
    query="Can I take ibuprofen with aspirin?"
    result=answer_query(query)
    print("Answer:", result["answer"])
    print("Sources:", result["sources"])    
    for s in result["sources"]:
        print(f"- Drug: {s['drug']}, Section: {s['section']}, Source: {s['source']}, URL: {s['url']}")