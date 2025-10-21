# rag_engine.py

import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
import openai
import os

class RAGEngine:
    def __init__(self, azure_endpoint=None, azure_key=None):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index = None
        self.docs = []
        self.azure_endpoint = azure_endpoint
        self.azure_key = azure_key
        if azure_endpoint and azure_key:
            openai.api_base = azure_endpoint
            openai.api_key = azure_key

    def load_data(self, staff_csv, holidays_csv):
        staff_df = pd.read_csv(staff_csv)
        holidays_df = pd.read_csv(holidays_csv)
        docs = []

        for _, row in staff_df.iterrows():
            docs.append(f"Staff: {row['name']}, Role: {row['user_type']}, "
                        f"Hours: {row['contracted_hours']}, NightOnly: {row['night_only']}, "
                        f"NewStaff: {row['new_staff']}, KeyWorker: {row['key_worker']}")
        for _, row in holidays_df.iterrows():
            docs.append(f"Holiday: {row['description']} on {row['date']}")
        self.docs = docs

        embeddings = self.model.encode(docs, convert_to_numpy=True)
        self.index = faiss.IndexFlatL2(embeddings.shape[1])
        self.index.add(embeddings)

    def retrieve(self, query, top_k=3):
        if not self.index:
            raise ValueError("RAG index not built. Call load_data() first.")
        query_vec = self.model.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_vec, top_k)
        results = [self.docs[i] for i in indices[0]]
        return results

    def ask_llm(self, query, retrieved_docs):
        context = "\n".join(retrieved_docs)
        prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"

        try:
            resp = openai.ChatCompletion.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300
            )
            return resp.choices[0].message["content"]
        except Exception as e:
            return f"LLM error: {e}"
