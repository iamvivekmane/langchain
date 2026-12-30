import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.runnables import RunnableSequence,RunnableParallel,RunnablePassthrough

load_dotenv()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

parser = StrOutputParser()

prompt1 = PromptTemplate(
    template='Generate a joke on {topic}',
    input_variables='topic'
)

prompt2 = PromptTemplate(
    template='Explain the joke {joke}',
    input_variables='joke'
)

joke_generation_chain = RunnableSequence(prompt1 | llm | parser)

parallel_chain = RunnableParallel({
    'joke':RunnablePassthrough(),
    'explaination':RunnableSequence(prompt2|llm|parser)
})

final_chain = RunnableSequence(joke_generation_chain | parallel_chain)

result = final_chain.invoke({'topic':'tech'})

print(result['joke'])
print(result['explaination'])