from sentence_transformers import SentenceTransformer

print("Loading model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Model loaded!")

sentence = "A transformer transfers electrical energy between circuits."

embedding = model.encode(sentence)

print("Embedding shape:", embedding.shape)
print("Embedding:", embedding)