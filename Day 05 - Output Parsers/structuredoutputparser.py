import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser 
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema

load_dotenv()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)


schema = [ResponseSchema(name='fact_1',description='fact 1 about the topic'),
          ResponseSchema(name='fact_2',description='fact 2 about the topic'),ResponseSchema(name='fact_3',description='fact 3 about the topic')
]

parser = StructuredOutputParser.from_response_schemas(schema)

template =  PromptTemplate(
    template = 'Tell me 3 facts about the {topic}\n {format_instructions}',
    input_variables=['topic'],
    partial_variables={'format_instructions':parser.get_format_instructions()}
)

prompt = template.invoke({'topic':'Tesla'})

chain = template | llm | parser

result = chain.invoke(prompt)

print(result)
