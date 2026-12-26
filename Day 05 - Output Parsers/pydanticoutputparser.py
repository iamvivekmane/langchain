import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser 
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema
from pydantic import BaseModel,Field


load_dotenv()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

class Person(BaseModel):
    name:str = Field(description=('Name of the person'))
    age:int = Field(gt=18,description=('Age of the person'))
    city:str = Field(description=('Name of the city person belongs to'))


parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template = 'Generate name,age,city of a {country} person\n {format_instructions}',
    input_variables = ['country'],
    partial_variables = {'format_instructions':parser.get_format_instructions()}
)


chain = template | llm | parser

final_result = chain.invoke({'country':'Japan'})

print(final_result)