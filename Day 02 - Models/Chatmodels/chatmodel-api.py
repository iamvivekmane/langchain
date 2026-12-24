# chatModel API call
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

model = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    temperature=1.1,
    max_completion_tokens=1000
)


result = model.invoke("write a poes on bikes")

# if we dont use .content then it will return the complete response from the model including metadata
# if we use .content then it will return the actual answer of the query only

print(result.content)
