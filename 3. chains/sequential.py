from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatOpenAI(
    model_name = "gpt-4o-mini",
    temperature = 0,
    max_tokens = 100
)

parser = StrOutputParser()

prompt1 = PromptTemplate(
    template = "write a detailed report on {topic}.",
    input_variables = ["topic"]
)

prompt2 = PromptTemplate(
    template = "write a 5 line summary on {text}.",
    input_variables = ["text"]
)

chain = prompt1 | llm | parser | prompt2 | llm | parser

final_result = chain.invoke({'topic': 'is ai bad or worse ?'}) 

print(final_result)


chain.get_graph().print_ascii()