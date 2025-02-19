from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Union

app = FastAPI()
model_name = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(model_name)

class EmbeddingRequest(BaseModel):
    input: Union[str, List[str]]
    model: str

class UsageStats:
    prompt_tokens: int = 0
    total_tokens: int = 0

@app.post("/v1/embeddings")
def get_embeddings(request: EmbeddingRequest):

    inputs = [request.input] if isinstance(request.input, str) else request.input

    embeddings = [model.encode(text).tolist() for text in inputs]
    
    response = {
        "object": "list",
        "data": [
            {
                "object": "embedding",
                "index": i,
                "embedding": emb
            }
            for i, emb in enumerate(embeddings)
        ],
        "model": request.model,
        "usage": {
            "prompt_tokens": 0,  
            "total_tokens": 0  
        }
    }
    
    return response

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
