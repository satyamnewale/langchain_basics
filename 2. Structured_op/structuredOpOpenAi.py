from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

class AnswerWithJustification(BaseModel):
    '''An answer to the user question along with justification for the answer.'''

    answer: str
    justification: str

model = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)

structured_model = model.with_structured_output(AnswerWithJustification)

result = structured_model.invoke(
    "What weighs more a pound of bricks or a pound of feathers"
)

print(result)
print(result.answer)
print(result.justification)