# embedding multiple documents
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

document = ["I am vivek","I am coder","I am a student"]

result = embedding.embed_documents(document,output_dimensionality=32)

print(str(result))