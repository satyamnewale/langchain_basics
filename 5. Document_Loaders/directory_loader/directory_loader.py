from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    "books",
    glob = "*.pdf",
    loader_cls = PyPDFLoader
)

# different patterns
# **/*.pdf
# **/*.txt
# data/*.csv
# **/*

# documents = loader.load()
# print(len(documents))

# print(documents[123].page_content)

# print(documents[123].metadata)

# lazy_load

docs = loader.lazy_load()

for doc in docs:
    print(doc.metadata)