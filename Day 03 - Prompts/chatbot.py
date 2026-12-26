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

# old method to maintain the list manually
# chatHistory = []

messages = [SystemMessage(content='You are a chatbot that helps people')]


while True:
    user_input = input("User :   ")
    # user_history = "User : "+user_input
    messages.append(HumanMessage(content=user_input))
    if user_input.lower() == 'exit':
        break
    
    result = llm.invoke(messages).content
    # result_history = "AI :"+result
    messages.append(AIMessage(content=result))
    print("AI   :  ",result)
    
print('the entire chat history is ',messages)