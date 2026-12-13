import chromadb
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="my_documents"
)
print("Collection created successfully")
collection.upsert(
    documents=[
        "A transformer transfers electrical energy between circuits.",
        "An electric motor converts electrical energy into mechanical energy.",
        "Python is a popular programming language."
    ],
    ids=["doc1", "doc2", "doc3"],
    metadatas=[
        {"subject": "Electrical"},
        {"subject": "Electrical"},
        {"subject": "Programming"}
    ]
)

print("Documents added successfully!")
results = collection.get(
    include=["documents", "embeddings" , "metadatas"]
)

print(results["embeddings"])
print(results["metadatas"])
results = collection.query(
    query_texts=["Which language is used for programming?"],
    n_results=2
)

print(results)