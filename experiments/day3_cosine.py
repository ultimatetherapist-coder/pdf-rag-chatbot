sentences = [
    "transformer transfers electrical energy",
    "transformer transfers electrical power",
    "pizza is my favourite food"
]

from math import sqrt

vocabulary = set()

for sentence in sentences:
    for word in sentence.split():
        vocabulary.add(word)

print(sorted(vocabulary))
vectors = []

for sentence in sentences:
    vector = []

    for word in sorted(vocabulary):
        if word in sentence.split():
            vector.append(1)
        else:
            vector.append(0)

    vectors.append(vector)

print(vectors)
def dot_product(a, b):
    result = 0

    for i in range(len(a)):
        result += a[i]*b[i]

    return result

print(dot_product(vectors[0], vectors[1]))
print(dot_product(vectors[0], vectors[2]))

def magnitude(vector):
    total = 0
    for i in range(len(vector)):
        total += vector[i]*vector[i]
    return sqrt(total)
print(magnitude(vectors[0]))
print(magnitude(vectors[1]))
print(magnitude(vectors[2]))
def cosine_similarity(a,b):
    dot = dot_product(a,b)
    mag_a = magnitude(a)
    mag_b = magnitude(b)
    similarity = dot/(mag_a*mag_b) 
    return similarity
