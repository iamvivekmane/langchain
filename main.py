import openai 
import langchain
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
load_dotenv()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    temperature=0.3,
)


response = llm.invoke("What is the capital of India?")
print(response.content)


def practice():
    cities = ['Maharashtra','Uttar pradesh','odisha']

    prompt = PromptTemplate.from_template("What is the capital of {country}?")

    for city in cities:
        chain = prompt | llm | StrOutputParser()
        print(chain.invoke({"country": city}))

practice()
