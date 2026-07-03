from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv 
from langchain_core.runnables import RunnableSequence, RunnableLambda, RunnableParallel

load_dotenv()

prompt1 = ChatPromptTemplate.from_template(
    "generate a tweet about {topic}."
)

prompt2 = ChatPromptTemplate.from_template(
    "generate a Linkedin post about {topic} in 200 words."
)

model = ChatOpenAI(
    model = "gpt-4o-mini",
    temperature = 1.5,
    max_tokens = 200
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'tweet' : RunnableSequence(prompt1, model, parser),
    'linkedin' : RunnableSequence(prompt2, model, parser),
})

result = parallel_chain.invoke({"topic": "bad is different than bad."})

print("tweet :",result['tweet'])
print("linkedin :",result['linkedin'])