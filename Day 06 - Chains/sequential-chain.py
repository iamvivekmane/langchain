import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from typing import TypedDict,Annotated,Optional,Literal
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

template1 = PromptTemplate(
    template= 'Generate a detailed report on {topic}',
    inputVariables =['topic']
)

template2 = PromptTemplate(
    template= 'Return most important 5 points from the following\n {report}',
    inputVariables =['report']
)

parser = StrOutputParser()

# sequential chain
chain = template1 | llm | parser | template2 | llm | parser

result = chain.invoke('Bikes')

chain.get_graph().print_ascii()

print(result)