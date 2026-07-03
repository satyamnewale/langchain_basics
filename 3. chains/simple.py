from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatOpenAI(
    model_name = "gpt-4o-mini",
    temperature = 0
)

parser = StrOutputParser()

template = PromptTemplate(
    template = "What is the capital of {country}?",
    input_variables = ["country"]
)

# prompt = template.format(country = "India")

# result = llm.invoke(prompt)

# final_result = parser.parse(result.content)

chain = template | llm | parser

final_result = chain.invoke({'country': 'India'})

print(final_result)

chain.get_graph().print_ascii()