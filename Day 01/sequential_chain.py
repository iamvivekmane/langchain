from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    temperature=0.3,
)


# Chain 1: write a synopsis given a play title and the era it is set in
synopsis_prompt = ChatPromptTemplate.from_template(
    """You are a playwright. Given the title of play and the era it is set in, \
it is your job to write a synopsis for that title.

Title: {title}
Era: {era}
Playwright: This is a synopsis for the above play:"""
)
synopsis_chain = synopsis_prompt | llm | StrOutputParser()

# Chain 2: write a review of the play given its synopsis
review_prompt = ChatPromptTemplate.from_template(
    """You are a play critic from the New York Times. Given the synopsis of play, \
it is your job to write a review for that play.

Play Synopsis:
{synopsis}
Review from a New York Times play critic of the above play:"""
)


review_chain = review_prompt | llm | StrOutputParser()

# Overall chain: run both in sequence and keep every variable in the output
overall_chain = (
    RunnablePassthrough.assign(synopsis=synopsis_chain)  
    .assign(review=review_chain)                         
)


result = overall_chain.invoke({"era":"millenial","title":"tempest"})
print(result)