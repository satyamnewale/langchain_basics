from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
import os
from langchain_core.output_parsers import PydanticOutputParser , StrOutputParser
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableBranch, RunnableLambda
from typing import Literal

load_dotenv()

llm = ChatOpenAI(
    model = "gpt-4o-mini",
    temperature = 0,
    max_tokens = 100
)

class feedback(BaseModel):
    sentiment : Literal['positive','negative'] = Field(description="The sentiment of the review")

parserMain = PydanticOutputParser(pydantic_object = feedback)
parser = StrOutputParser()

prompt = PromptTemplate(
    template = "Classify the sentiment of following feedback text \n {feedback} \n{format_instruction}.",
    input_variables = ["feedback"],
    partial_variables={"format_instruction": parserMain.get_format_instructions()}
)

# classifier_chain = prompt | llm | parser

# result = classifier_chain.invoke({"feedback": "The product is very good but i didnt like the packaging ,after all it was not worth the money."}).sentiment

# print(result)

promptPsv = PromptTemplate(
    template = 'write an appropriate resopnse to this positive feedback \n {feedback}',
    input_variables = ["feedback"]
)

promptNgt = PromptTemplate(
    template = 'write an appropriate resopnse to this negative feedback \n {feedback}',
    input_variables = ["feedback"]
)

classifier_chain = prompt | llm | parserMain

brach_chain = RunnableBranch(
    (lambda x: x.sentiment == 'positive', promptPsv | llm | parser),
    (lambda x: x.sentiment == 'negative', promptNgt | llm | parser),
    RunnableLambda(lambda x : "could not find sentiment")
) 

chain = classifier_chain | brach_chain

result = chain.invoke({"feedback": "The product is very good but i didnt like the packaging ,after all it was worth the money."})

print(result)


# new version and use of RunnableBranch and RunnableLambda and chatpromptTemplate
from dotenv import load_dotenv

from typing import Literal
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import (
    PydanticOutputParser,
    StrOutputParser,
)
from langchain_core.runnables import RunnableBranch, RunnableLambda

load_dotenv()

# ---------------------------
# LLM
# ---------------------------

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    max_tokens=100,
)

# ---------------------------
# Pydantic Model
# ---------------------------

class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="Sentiment of the feedback"
    )

# ---------------------------
# Output Parsers
# ---------------------------

parser_main = PydanticOutputParser(
    pydantic_object=Feedback
)

parser = StrOutputParser()

# ---------------------------
# Classification Prompt
# ---------------------------

classification_prompt = ChatPromptTemplate.from_template(
    """
Classify the sentiment of the following feedback.

Feedback:
{feedback}

{format_instructions}
"""
).partial(
    format_instructions=parser_main.get_format_instructions()
)

# ---------------------------
# Positive Prompt
# ---------------------------

positive_prompt = ChatPromptTemplate.from_template(
    "Write a polite response to this positive feedback:\n\n{feedback}"
)

# ---------------------------
# Negative Prompt
# ---------------------------

negative_prompt = ChatPromptTemplate.from_template(
    "Write a polite response to this negative feedback:\n\n{feedback}"
)

# ---------------------------
# Classification Chain
# ---------------------------

classifier_chain = (
    classification_prompt
    | llm
    | parser_main
)

# ---------------------------
# Branch
# ---------------------------

branch_chain = RunnableBranch(
    (
        lambda x: x.sentiment == "positive",
        positive_prompt | llm | parser,
    ),
    (
        lambda x: x.sentiment == "negative",
        negative_prompt | llm | parser,
    ),
    RunnableLambda(
        lambda _: "Could not determine sentiment."
    ),
)

# ---------------------------
# Final Chain
# ---------------------------

chain = classifier_chain | branch_chain

# ---------------------------
# Run
# ---------------------------

result = chain.invoke(
    {
        "feedback": "The product is very good but I didn't like the packaging."
    }
)

print(result)