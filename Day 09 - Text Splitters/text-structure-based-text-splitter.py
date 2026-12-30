from langchain_classic.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# RecursiveCharacterTextSplitter

loader = PyPDFLoader('english-as-he.pdf')

data = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 300,
    chunk_overlap = 0,
)

result = splitter.split_documents(data)

print(result)









