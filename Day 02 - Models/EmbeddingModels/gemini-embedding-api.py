# embedding a single line
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")


result = embedding.embed_query("Delhi is capital of india",output_dimensionality=32)

print(str(result))