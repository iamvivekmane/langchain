from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(repo_id="openai/gpt-oss-20b",
                          task="text-generation")


model = ChatHuggingFace(llm=llm)


result = model.invoke("Who is prime minister of india").content

print(result)