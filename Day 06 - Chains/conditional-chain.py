import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel,Field
from typing import Literal

load_dotenv()

model = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

parser = StrOutputParser()

class feedback(BaseModel):
    sentiment : Literal['positive','negative'] = Field(description=('Give sentiment of feedback'))

parser2 = PydanticOutputParser(pydantic_object=feedback)

prompt1 = PromptTemplate(
    template= 'Classify the sentiment of the following feedback text into either positive or negative \n {feedback} \n {format_instructions}',
    input_variables=['feedback'],
    partial_variables={'format_instructions':parser2.get_format_instructions()}
)

prompt2 = PromptTemplate(
    template= 'Write a appropriate response to this positive feedback \n {feedback}',
    input_variables=['feedback']
)

prompt3 = PromptTemplate(
    template= 'Write a appropriate response to this negative feedback \n {feedback}',
    input_variables=['feedback']
)

classifier_chain = prompt1 | model | parser2

branch_chain = RunnableBranch(
    (lambda x:x.sentiment == 'positive' , prompt2 | model | parser),
    (lambda x:x.sentiment == 'negative' , prompt3 | model | parser),
    (RunnableLambda(lambda x:'could not find any sentiment'))
)

chain = classifier_chain | branch_chain

result = chain.invoke({'feedback':'The smartphone looks crazy'})

print(result)

# chain.get_graph().print_ascii()