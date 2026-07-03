from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "meta-llama/Llama-3.1-8B-Instruct",
    task = "text-generation",
    huggingfacehub_api_token= os.getenv("HF_API_KEY")
)

model = ChatHuggingFace(
    llm = llm,
    temperature = 0
)

# 1st prompt -> detail report
template1 = PromptTemplate(
    template = "Write detailed report on {topic}.",
    input_variables = ["topic"]
)

# 2nd prompt -> summary report
template2 = PromptTemplate(
    template = "Write a 5 line summary report on {text}.",
    input_variables = ["text"]
)

parser = StrOutputParser()

chain = template1 |model | parser | template2 | model | parser

result = chain.invoke({"topic": 'Black Holes.'})

print(result)