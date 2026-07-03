from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv 
from langchain_core.runnables import RunnableSequence, RunnableLambda

load_dotenv()

prompt1 = ChatPromptTemplate.from_template(
    "write a joke about {topic}."
)

prompt2 = ChatPromptTemplate.from_template(
    "explain the joke \n {joke}."
)

model = ChatOpenAI(
    model = "gpt-4o-mini",
    temperature = 1,
    max_tokens = 100
)

parser = StrOutputParser()

printer = RunnableLambda(lambda x: (print(x), x)[1])

chain = RunnableSequence(prompt1, model , parser, printer, prompt2, model, parser)

result = chain.invoke({"topic": "tried singing but rapped"})

print(result)