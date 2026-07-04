from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
)

loader = PyPDFLoader("fullbook.pdf")

documents = loader.load()

documents = splitter.split_documents(documents)

print(documents[24].page_content)
print("******")
print(documents[25].page_content)

# does based on level:
#  1. paragraph -> this works at paragraph level "\n\n" , if not paragraphs present then tries at sentences level
#  2. sentences -> this works at sentences level "\n", if not sentences present then tries at words level
#  3. words -> this works at words level " ", if not words present then tries at characters level
#  4. characters -> at worst case non is present then it tries to split on characters level "".