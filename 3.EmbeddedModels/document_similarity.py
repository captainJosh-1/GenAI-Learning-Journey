from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

embedding = HuggingFaceEmbeddings(model ="sentence-transformers/all-MiniLM-L6-v2")

documents =[
"Virat Kohli is known for his aggression, consistency, and passion for cricket",
"Rohit Sharma is admired for his elegant batting and incredible six-hitting ability",
"Chetan Rajput is an aspiring cricketer who dreams of making his mark.",
"AB de Villiers is celebrated for his 360-degree batting and extraordinary creativity"
]

query = "tell me about virat kohli"

doc_embeddings = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)

scores = cosine_similarity([query_embedding] , doc_embeddings)[0]

index , score = sorted(list(enumerate(scores)),key = lambda x:x[1])[-1]

print(query)
print(documents[index])
print("similarity score is:" , score)