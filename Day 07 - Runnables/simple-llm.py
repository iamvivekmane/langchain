import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

load_dotenv()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

prompt = PromptTemplate(
    template='suggest a catchy blog title about {topic}',
    input_variables=['topic']
)

topic = input('Enter a topic : ')

print("Loading...")

formatted_prompt = prompt.format(topic=topic)

blog_title = llm.invoke(formatted_prompt).content


print('Suggested : ',blog_title)