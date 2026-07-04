from langchain_community.document_loaders import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

class LocalEmbeddings(Embeddings):
    def __init__(self, model_path):
        self.model = SentenceTransformer(model_path)

    def embed_documents(self, texts):
        return self.model.encode(texts).tolist()

    def embed_query(self, text):
        return self.model.encode(text).tolist()


loader = PyPDFLoader("fullbook.pdf")

embeddings = LocalEmbeddings(
    r"D:\model\bge-base-en-v1.5"
)

splitter = SemanticChunker(
    embeddings=embeddings,
    breakpoint_threshold_type= "percentile"
)

documents = loader.load()

docs = splitter.split_documents(documents)

print("Number of chunks:", len(docs))

print("=" * 80)

print(docs[0].page_content)