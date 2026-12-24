from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
import numexpr
# it will print the internal working steps
from langchain_core.globals import set_debug
set_debug(True)


load_dotenv()


llm = ChatOpenAI(model="openrouter/free", api_key=os.getenv("OPENROUTER_API_KEY"),
                 base_url="https://openrouter.ai/api/v1", temperature=0.7)

wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())

# @tool
# def calculator(expression: str) -> str:
#     """Evaluate a math expression, e.g. '2026 - 1987'."""
#     return str(numexpr.evaluate(expression))

agent = create_agent(llm, [wikipedia])
print(agent.invoke({"messages": [("user", "How old is Varun Dhawan in 2029?")]})["messages"][-1].content)