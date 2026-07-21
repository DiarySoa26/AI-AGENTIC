# from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_milvus import Milvus
from langchain_nomic import NomicEmbeddings
from langchain_community.document_loaders import PyPDFLoader

def load_pdf(path):
    return PyPDFLoader(str(path)).load()

# results = load_pdf("Molecular-plant-pathology-2024-baudin-pyricularia oryzae-lab-star-and-field-scourge.pdf")

# print(f"nombre de pages : {len(results)}")


PDFPATH = "Molecular-plant-pathology-2024-baudin-pyricularia oryzae-lab-star-and-field-scourge.pdf"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

MILVUS_URL = "http://localhost:19530"
INDEX_PARAMS = {
    "index_type": "HNSW",
    "metric_type": "IP",
    "params": {"M": 16, "efConstruction": 256},
}

EMBEDDINGS = NomicEmbeddings(model="nomic-embed-test-v1.5")
COLLECTION_NAME = "riz_knowledge"

def clean_metadata(documents):
    for doc in documents:
        doc.metadata = {
            key.replace("-", "_"): value
            for key, value in doc.metadata.items()
        }
    return documents

def main():
    documents = load_pdf(PDFPATH)
    documents = clean_metadata(documents)
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(documents)

    vector_store = Milvus.from_documents(
        chunks,
        connection_args={"uri": MILVUS_URL},
        embedding=EMBEDDINGS,
        collection_name=COLLECTION_NAME,
        # embedding_name=EMBEDDINGS,
        index_params=INDEX_PARAMS,
        drop_old=True
    )

    print("ingestion completed")
    return vector_store

import asyncio
asyncio.run(main())