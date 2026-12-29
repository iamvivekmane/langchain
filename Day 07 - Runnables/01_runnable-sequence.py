import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.runnables import RunnableSequence

load_dotenv()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

parser = StrOutputParser()

prompt1 = PromptTemplate(
    template='write a joke about {topic}',
    input_variables='topic'
)

prompt2 = PromptTemplate(
    template='Explain me the joke {joke}',
    input_variables='joke'
)

chain = RunnableSequence(prompt1 | llm | parser | prompt2 |llm | parser)

result = chain.invoke({'topic':'cars'})

print(result)