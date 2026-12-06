from sentence_transformers import SentenceTransformer
from sentence_transformers import util
model = SentenceTransformer("all-MiniLM-L6-v2")
sentence =  ["A transformer transfers electrical energy between circuits.",
"A transformer transfers power between electrical circuits.",
"I enjoy eating delicious food."
]
embedding = model.encode(sentence)
print(embedding)
print(embedding.shape)
similarity_1 = util.cos_sim(embedding[0],embedding[1])
similarity_2 = util.cos_sim(embedding[0],embedding[2])
print("similarity_1: ",similarity_1)
print("similarity_2: ",similarity_2)