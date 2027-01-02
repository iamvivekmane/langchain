from langchain_community.retrievers import WikipediaRetriever

# initialization
retriever = WikipediaRetriever(top_k_results=2, lang="en")

query = "Explain why tech boomed in india?"

docs = retriever.invoke(query)

print(docs)

for i,doc in enumerate(docs):
    print("Result ",i+1)
    print(doc.page_content)
    print("-------------")