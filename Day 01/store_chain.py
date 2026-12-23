import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# it will print the internal working steps
from langchain_core.globals import set_debug
set_debug(True)

load_dotenv()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    temperature=0.3,
)

# Step 1 : Search for a name of the store
prompt1 = PromptTemplate.from_template("Suggest one name for an ecommerce store that sells {product}. Reply with only the name")

chain1 = prompt1 | llm | StrOutputParser()


# step 2 : Get list of products from that store
prompt2 = PromptTemplate.from_template("List 5 products sold at the store {store}. Reply with only a comma separated list.")

chain2 = prompt2 | llm | StrOutputParser()


# create a complete chain
chain = (
    {"product": RunnablePassthrough()}
    | RunnablePassthrough.assign(store=chain1)
    | RunnablePassthrough.assign(products=chain2)
)

result = chain.invoke("Tshirts")
# print(result)

print(result['product'])
print(result['store'])
print(result['products'])

