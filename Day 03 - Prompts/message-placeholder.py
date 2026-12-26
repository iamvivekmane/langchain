from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage,HumanMessage
from langchain_core.prompts import MessagesPlaceholder
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

chat_template = ChatPromptTemplate([
    ('system','You are a helpful customer support agent'),
    MessagesPlaceholder(variable_name='chat_history'),
    ('human','{query}')
])

chat_history = []

with open('history.txt') as f:
    chat_history.extend(f.readlines())



prompt = chat_template.invoke(
    {'query' : "I haven't got any refund",
     'chat_history':chat_history})

print(prompt)

result = llm.invoke(prompt)

print(result.content)