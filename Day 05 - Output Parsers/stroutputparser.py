import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

template1 = PromptTemplate(
    template = 'write a detailed report on {topic}',
    input_variables=['topic']
)
template2 = PromptTemplate(
    template = 'write a 5 line summary on following text \n {text}',
    input_variables=['text']
)


# without StrOutputParser

# propmt1= template1.invoke({'topic':'black hole'})

# result1 = llm.invoke(propmt1).content

# propmt2= template2.invoke({'text':result1})

# result2 = llm.invoke(propmt2).content

# print(result2)



# with StrOutputParser

parser = StrOutputParser()

chain =  template1 | llm | parser | template2 | llm | parser

result = chain.invoke({'topic':'RAG'})

print(result)

