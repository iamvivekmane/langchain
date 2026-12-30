from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document


load_dotenv()

doc1 = Document(
    page_content="Virat Kohli is one of the most successful and consistent batsmen in IPL history. Known for his aggressive batting style and fitness, he is a key player for his side.",
    metadata={"team": "Royal Challengers Bangalore"}
)
doc2 = Document(
    page_content="Rohit Sharma is the most successful captain in IPL history, leading Mumbai Indians to five titles. He's known for his calm leadership and elegant batting.",
    metadata={"team": "Mumbai Indians"}
)
doc3 = Document(
    page_content="MS Dhoni, famously known as Captain Cool, has led Chennai Super Kings to multiple IPL titles. His finishing skills, wicketkeeping and calm decisions are legendary.",
    metadata={"team": "Chennai Super Kings"}
)
doc4 = Document(
    page_content="Jasprit Bumrah is one of the finest fast bowlers in the IPL. His unusual action and accurate yorkers make him dangerous in the final overs.",
    metadata={"team": "Mumbai Indians"}
)
doc5 = Document(
    page_content="Ravindra Jadeja is a skilful all-rounder who contributes with left-arm spin, lower-order batting and brilliant fielding.",
    metadata={"team": "Rajasthan Royals"}
)

docs = [doc1,doc2,doc3,doc4,doc5]


vector_store = Chroma(
    embedding_function=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"),
    persist_directory="chroma_db",
    collection_name="sample"
)

# CREATE
# add documents to vector store
# vector_store.add_documents(docs)


# READ
# # search documents
# # k controls how much similar documents to return
# query1 = vector_store.similarity_search(query='who is the best batsmen',k=1)

# search docuements with score 
# the lesser the score the closer the similar document with the query
# score shows the distance
# query2 = vector_store.similarity_search_with_score(query='who is the best bowler',k=1)
# print(query2)


# UPDATE
# update the document with the id
# updated_doc = Document(
#     page_content="Known for his sharp cricketing brain, Jasprit Bumrah leads India's pace attack across formats. Batters struggle to read his slower balls and bouncers, and captains trust him when a match is on the line.",
#     metadata={"team": "Mumbai Indians"}
# )

# vector_store.update_document(document_id='fc7f579f-113f-47c0-957c-2cde7084218e',document=updated_doc)


# DELETE
vector_store.delete(ids=['4f71b43c-bce0-4bbe-890d-2cafce4409be'])

print(vector_store.get(include=['embeddings','documents','metadatas']))
