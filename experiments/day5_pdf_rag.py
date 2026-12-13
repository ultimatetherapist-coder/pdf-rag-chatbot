from pypdf import PdfReader

reader = PdfReader("sample.pdf")
full_text = ""
for page in reader.pages:
    text = page.extract_text()
    full_text = full_text + text + "\n"
    print(text)
words = full_text.split()
chunk_size = 50
overlap = 10 
chunks = []
for word in range(0,len(words),chunk_size-overlap):
    chunk = " ".join(words[word:word+chunk_size])
    chunks.append(chunk)
print(chunks)
print("Total chunks:", len(chunks))
import chromadb

client = chromadb.PersistentClient(path="./pdf_chroma_db")

collection = client.get_or_create_collection(
    name="pdf_documents"
)

ids = [f"chunk_{i}" for i in range(len(chunks))]

metadatas = [
    {"source": "sample.pdf", "chunk_number": i}
    for i in range(len(chunks))
]

collection.upsert(
    documents=chunks,
    ids=ids,
    metadatas=metadatas
)

print("PDF chunks stored successfully!")
results = collection.query(
    query_texts=["What is Retrieval-Augmented Generation?"],
    n_results=2
)

print("\nRetrieved Documents:")
print(results["documents"])

print("\nDistances:")
print(results["distances"])

print("\nMetadata:")
print(results["metadatas"])