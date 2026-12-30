from langchain_classic.document_loaders import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os
from dotenv import load_dotenv

load_dotenv()

textSplitter = SemanticChunker(
    GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"),
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1
)

text = """Farmers were working hard in the fields, preparing the soil and planting seeds.
The sun was bright and the air smelled of earth.
The IPL is the biggest cricket league in the world.
People all over the world watch the matches and cheer for their favourite teams.
Terrorism is a serious danger to peace and safety.
It causes harm to people and creates fear in cities and villages.
"""

result = textSplitter.split_text(text)

print(result[0])
print(result[1])









