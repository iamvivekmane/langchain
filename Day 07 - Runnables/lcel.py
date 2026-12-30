import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.runnables import RunnableSequence,RunnableBranch,RunnablePassthrough

load_dotenv()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

def word_counter(text):
    return len(text.split())

parser = StrOutputParser()

prompt1 = PromptTemplate(
    template='Generate a 10 line explaination on {topic}',
    input_variables='topic'
)

# both will work the same
# normal RunnableSequence syntax
report_generation_chain = RunnableSequence(prompt1,llm, parser)

# using LangChain Expression Language
using_lcel = prompt1 | llm | parser

result1 = report_generation_chain.invoke({'topic':'tech'})


result2 = report_generation_chain.invoke({'topic':'AI'})

print(result1)
print(result2)