from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv 
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough

load_dotenv()

prompt1 = ChatPromptTemplate.from_template(
    "write a joke about {topic}."
)

prompt2 = ChatPromptTemplate.from_template(
    "explain the joke \n {joke}."
)

model = ChatOpenAI(
    model = "gpt-4o-mini",
    temperature = 1.5,
    max_tokens = 200
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'joke' : RunnablePassthrough(),
    'explain' : RunnableSequence(prompt2, model, parser),
})

final_chain = RunnableSequence(prompt1, model , parser , parallel_chain)
result = final_chain.invoke({"topic": "under the hood, wood !"})

print("joke :", result["joke"])
print("*"*100,"\nexplain :", result["explain"])