import os
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import GoogleGenerativeAIEmbeddings


load_dotenv()

llm = ChatOpenAI(
    model="openrouter/free",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

parser = StrOutputParser()




# Step 1: Your source documents
documents = [
    Document(page_content="LangChain helps developers build LLM applications easily."),
    Document(page_content="Chroma is a vector database optimized for LLM-based search."),
    Document(page_content="Embeddings convert text into high-dimensional vectors."),
    Document(page_content="OpenAI provides powerful embedding models."),
]

# Step 2 : Initialize embedding model
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

# Step 3 : Create chroma vector store in memory
vector_store = Chroma.from_documents(
    documents = documents,
    embedding = embedding_model,
    collection_name = 'my_collection'
)

# Step 4 : convert vector store into a retriever
retriever = vector_store.as_retriever(search_kwargs={"k":2})

query ="What chroma is used for"
result = retriever.invoke(query)

for i,doc in enumerate(result):
    print('Result ',i+1)
    print(doc.page_content)
    print('-------------------------')