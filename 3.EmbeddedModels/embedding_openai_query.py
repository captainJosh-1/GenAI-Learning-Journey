from langchain_huggingface import HuggingFaceEmbeddings 
from dotenv import load_dotenv

load_dotenv()

# i use hf model instead of openai embedding model and that model have the default 384 dimension of vector so i ignore it 

embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
result = embedding.embed_query("Delhi is the capital of india")

print(str(result)) 