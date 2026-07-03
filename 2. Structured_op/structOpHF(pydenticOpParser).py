#  we can enfore schema in StructureOutputParser but not in JSONOutputParseer
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
import os
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "Qwen/Qwen2.5-7B-Instruct",
    task = "text-generation",
    huggingfacehub_api_token= os.getenv("HF_API_KEY")
)

model = ChatHuggingFace(
    llm = llm,
    temperature = 0
)

class Person(BaseModel):
    name : str = Field(description = "Name of the person")
    age : int = Field(gt = 18,lt = 120, description = "Age of the person")
    city : str = Field(description = "City of the person")

parser = PydanticOutputParser(pydantic_object = Person)

template = PromptTemplate(
    template = "Generate the name, age and city of fictional {place} person \n {format_instruction}",
    input_variables = ["place"],
    partial_variables = {"format_instruction": parser.get_format_instructions()}
)

# prompt = template.format(place = "liability")

# result = model.invoke(prompt)

# final_result = parser.parse(result.content)

chain = template | model | parser

final_result = chain.invoke("")

print(final_result)