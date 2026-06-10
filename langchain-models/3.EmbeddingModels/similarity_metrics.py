import os

import numpy as np
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError(
        "OPENAI_API_KEY is not set. Add it to a .env file at the project root "
        "or export it in your shell before running this script."
    )

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

query_embedding = embeddings.embed_query("What is cricket?")
document_embedding = embeddings.embed_query(
    "Cricket is a bat-and-ball game played between two teams."
)


def cosine_similarity(vec1, vec2):
    dot = np.dot(vec1, vec2)
    return dot / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

similarity = cosine_similarity(query_embedding, document_embedding)
print("Cosine Similarity:", similarity)
