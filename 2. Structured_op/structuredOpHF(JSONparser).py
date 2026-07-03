from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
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

parser = JsonOutputParser()

template = PromptTemplate(
    template = "Give me the mane, age and city of fictional person \n {format_instruction}",
    input_variables = [],
    partial_variables = {"format_instruction": parser.get_format_instructions()}
)

# prompt = template.format()

# result = model.invoke(prompt)
# final_result = parser.parse(result.content)

chain = template | model | parser

final_result = chain.invoke({}) # we expect a argument and if not then send empty dictionary

print(final_result)