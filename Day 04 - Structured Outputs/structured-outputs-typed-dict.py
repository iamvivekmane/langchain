import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from typing import TypedDict

load_dotenv()
llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# normal TypedDict
class review(TypedDict):
    summary:str
    sentiment:str



structued_model = llm.with_structured_output(review)

result = structued_model.invoke("""The hardware is great, but the software feels bloated. There are too many
pre-installed apps that I can't remove. Also, the UI looks outdated compared to other
brands. Hoping for a software update to fix this.""")

print(result)

print(type(result))


# we've got the output in the structured format and we can extract the data from it
print(result['sentiment'])

print(result['summary'])