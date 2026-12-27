import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
parser = StrOutputParser()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

prompt = PromptTemplate(
    template='suggest a catchy blog title about {topic}',
    input_variables=['topic']
)

topic_input = input('Enter a topic : ')

chain = prompt| llm | parser

result = chain.invoke(topic_input)

print(result)