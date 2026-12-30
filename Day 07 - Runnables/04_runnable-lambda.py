import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser 
from langchain_core.runnables import RunnableSequence,RunnableParallel,RunnablePassthrough,RunnableLambda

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
    template='Generate a joke on {topic}',
    input_variables='topic'
)

joke_generation_chain = RunnableSequence(prompt1 | llm | parser)

parallel_chain = RunnableParallel({
    'joke':RunnablePassthrough(),
    'count':RunnableLambda(word_counter)
})

final_chain = RunnableSequence(joke_generation_chain | parallel_chain)

result = final_chain.invoke({'topic':'tech'})

print(result['joke'])
print(result['count'])