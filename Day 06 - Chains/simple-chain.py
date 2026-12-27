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

template = PromptTemplate(
    template= 'give me 5 interesting facts about {topic}',
    inputVariables =['topic']
)

# without chain

# prompt = template.invoke('Tech')
# result  = llm.invoke(prompt).content
# print(result)


# with simple chain

parser = StrOutputParser()

chain = template | llm | parser

result = chain.invoke('Bikes')

chain.get_graph().print_ascii()

print(result)