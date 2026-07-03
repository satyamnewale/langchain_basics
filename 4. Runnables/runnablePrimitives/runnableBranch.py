from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv 
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda, RunnableBranch

load_dotenv()

prompt1 = ChatPromptTemplate.from_template(
    "write a detailed report on {topic}."
)

prompt2 = ChatPromptTemplate.from_template(
    "Summarize the report \n {text}."
)

model = ChatOpenAI(
    model = "gpt-4o-mini",
    temperature = 1.5,
    max_tokens = 200
)

parser = StrOutputParser()

report_chain = RunnableSequence(prompt1, model, parser)

branch_chain = RunnableBranch(
    (lambda x : len(x.split()) > 100,
     RunnableSequence(prompt2, model, parser),
    ),
    RunnablePassthrough()
)

final_chain = RunnableSequence(report_chain, branch_chain)

result = final_chain.invoke({"topic": "who has worst ideology , hitler or stalin ?"})

print(result)