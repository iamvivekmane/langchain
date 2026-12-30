from langchain_classic.document_loaders import PyPDFLoader,TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter,Language

# RecursiveCharacterTextSplitter

loader = TextLoader('details.txt')

data = loader.load()

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.MARKDOWN,
    chunk_size = 400,
    chunk_overlap = 0,
)

result = splitter.split_documents(data)

print(result[0])
print("----------------------")
print(result[1])
print("----------------------")
print(result[2])
print("----------------------")









