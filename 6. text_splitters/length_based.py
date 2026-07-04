from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(
    separator="",
    chunk_size=1000,
    chunk_overlap=150,
)

loader = PyPDFLoader("fullbook.pdf")

documents = loader.load()

documents = splitter.split_documents(documents)

print(documents[24].page_content)
print("******")
print(documents[25].page_content)