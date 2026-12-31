from langchain_huggingface import HuggingFaceEmbeddings 
from dotenv import load_dotenv

load_dotenv()


embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

documents = [
    "delhi is the capial of india",
    "Nu is the capital of DIU",
    "paris is the capital of France"
]
result = embedding.embed_documents(documents)

print(str(result))