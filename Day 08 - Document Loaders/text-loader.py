import os
from langchain_community.document_loaders import TextLoader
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

loader = TextLoader('cricket.txt')

document = loader.load()

# # it is a list of documents
# print(type(document))

# # 1
# print(len(document))

# # <class 'langchain_core.documents.base.Document'>
# print(type(document[0]))

# print(document[0].page_content)

prompt = PromptTemplate(
    template='Summarize the following text in 5 lines \n {text}',
    input_variables={'text'}
)

parser = StrOutputParser()

chain = prompt | llm | parser

print('The summary in 5 lines is')
result = chain.invoke({'text':document[0].page_content})

print(result)