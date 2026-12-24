# searching for similiar documents
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

document = [
"Honeybees communicate the location of flowers to each other by performing a waggle dance",
"The Chandrayaan-3 mission made india the first country to land near the Moon's south pole",
"A good cup of filter coffee depends as much on fresh grounds as on the brewing method"
]

# embed documents
embedded_docs = embedding.embed_documents(document)

# input user search query
query = input("Enter the search query    : ")

# embed search query
embedded_query = embedding.embed_query(query)

# find the cosine_similarity between documents and query
scores = cosine_similarity([embedded_query],embedded_docs)[0]

# print(sorted(list(enumerate(scores)),key= lambda x:x[1])[-1])

# find the index of the best matching document

# first iterate through the list of scores and get index along with scores
# sort the scores in ascending order based on score not index
# find out the last element from the list (maximum score)
# take the index of the last element 
result_index = sorted(list(enumerate(scores)),key= lambda x:x[1])[-1][0]

# print the best matching document
print('Best matching document is :',document[result_index])

