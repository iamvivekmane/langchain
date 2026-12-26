from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

messages = [SystemMessage(content='You are a helpful assistant'),
            HumanMessage(content='Explain me langchain')]

result = llm.invoke(messages)
messages.append(AIMessage(content=result))
print(messages)