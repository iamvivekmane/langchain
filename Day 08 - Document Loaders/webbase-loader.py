import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.document_loaders import WebBaseLoader,PyPDFLoader
from bs4 import BeautifulSoup

load_dotenv()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

url = 'https://www.flipkart.com/ai-nova-2-5g-purple-64-gb/p/itm07c0f38f44c5c?pid=MOBHKHPYYEJCZCAA&param=876&BU=Mobile&pageUID=1798606491778'

loader = WebBaseLoader(url)

documents = loader.load()

prompt = PromptTemplate(
    template='Answer the question {question} based on following text \n {text}',
    input_variables={'question','text'}
)
parser = StrOutputParser()

chain = prompt | llm | parser

result = chain.invoke({'question':'What processor does this have','text':documents[0].page_content})

print(result)
