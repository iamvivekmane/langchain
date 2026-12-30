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
    template='Generate a report on {topic}',
    input_variables='topic'
)

prompt2 = PromptTemplate(
    template='Summarize the report within 500 words {report}',
    input_variables='report'
)

report_generation_chain = RunnableSequence(prompt1 | llm | parser)

summarization_chain = RunnableSequence(prompt2|llm|parser)

branch = RunnableBranch(
    (lambda x:len(x.split())>500,summarization_chain),
    RunnablePassthrough()
)

final_chain = RunnableSequence(report_generation_chain,branch)

result = final_chain.invoke({'topic':'tech'})

print(result)