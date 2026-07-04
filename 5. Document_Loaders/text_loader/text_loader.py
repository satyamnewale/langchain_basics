from langchain_community.document_loaders import TextLoader
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

prompt = ChatPromptTemplate.from_template(
    "write a summary of poem {poem}."
)

model = ChatOpenAI(
    model = "gpt-4o-mini",
    temperature = 0.5,
    max_tokens = 300
)

loader = TextLoader("cricket.txt", encoding="utf-8")

# documnet contains list of documents
documents = loader.load()

# each element in documents is a <class 'langchain_core.documents.base.Document'>
# print(type(documents[0]))

# each document has a page_content and metadata ,eg:
{
    "page_content": """The captain reads the silence as a scholar reads the sky,
    Predicting where the ball will soar and where it soon will fly.""",
    "metadata": {}
}

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({'poem': documents[0].page_content})

print(result)