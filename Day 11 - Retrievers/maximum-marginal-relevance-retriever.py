import os
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import GoogleGenerativeAIEmbeddings


load_dotenv()

llm = ChatOpenAI(
    model='openrouter/free',
    api_key=os.getenv('OPENROUTER_API_KEY'),
    base_url='https://openrouter.ai/api/v1',
)

parser = StrOutputParser()




# Step 1: Your source documents
docs = [
    Document(page_content='LangChain makes it easy to work with LLMs.'),
    Document(page_content='LangChain is used to build LLM based applications.'),
    Document(page_content='Chroma is used to store and search document embeddings.'),
    Document(page_content='Embeddings are vector representations of text.'),
    Document(page_content='MMR helps you get diverse results when doing similarity search.'),
    Document(page_content='LangChain supports Chroma, FAISS, Pinecone, and more.'),
]

# Step 2 : Initialize embedding model
embedding_model = GoogleGenerativeAIEmbeddings(model='gemini-embedding-001')

# Step 3 : Create chroma vector store in memory
vector_store = FAISS.from_documents(
    documents = docs,
    embedding = embedding_model,
)

# Step 4 : convert vector store into a retriever
retriever = vector_store.as_retriever(
    search_type='mmr', # it enables mmr
    search_kwargs={'k':3,'lambda_mult':1})

query ='What is langchain'
result = retriever.invoke(query)

for i,doc in enumerate(result):
    print('Result ',i+1)
    print(doc.page_content)
    print('-------------------------')