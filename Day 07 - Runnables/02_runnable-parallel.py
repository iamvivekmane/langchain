import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.runnables import RunnableSequence,RunnableParallel

load_dotenv()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

parser = StrOutputParser()

prompt1 = PromptTemplate(
    template='write a tweet on {topic}',
    input_variables='topic'
)

prompt2 = PromptTemplate(
    template='write a linkedIn post on {topic}',
    input_variables='topic'
)

# chain1 = RunnableSequence(prompt1 | llm | parser)

# chain2 = RunnableSequence(prompt2 |llm | parser)

parallel_chain = RunnableParallel({
    'x':RunnableSequence(prompt1|llm|parser),
    'post':RunnableSequence(prompt2|llm|parser)
})

result = parallel_chain.invoke({'topic':'Python'})


# destructured from the dictionary
print(result['x'])
print("*****************************")
print(result['post'])