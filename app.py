import json
import os
import re
import uuid
from typing import List, Tuple
from dataclasses import dataclass
import numpy as np
import faiss
from dotenv import load_dotenv
from tavily import TavilyClient
from groq import Groq
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not set")
if not TAVILY_API_KEY:
    raise ValueError("TAVILY_API_KEY not set")


@dataclass
class Document:
    id: str
    url: str
    title: str
    text: str


@dataclass
class Chunk:
    id: str
    doc_id: str
    url: str
    text: str


class AutonomousResearchAnalystGroq:

    def __init__(
            self,
            chat_model: str = "llama-3.1-8b-instant",
            embed_model: str = "BAAI/bge-small-en-v1.5",
            chunk_size: int = 800,
            chunk_overlap: int = 150,
            top_k: int = 10
    ):
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k

        self.groq = Groq(api_key=GROQ_API_KEY)

        self.tavily = TavilyClient(api_key=TAVILY_API_KEY)

        self.embedder = HuggingFaceBgeEmbeddings(
            model_name=self.embed_model,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )

        self.index = None
        self.chunks: List[Chunk] = []
        self.embedding_dim = None

        self.load_vector_db()


    def save_vector_db(self, index_path="vectors.index", meta_path="chunks.json"):
        if self.index is None:
            return

        faiss.write_index(self.index, index_path)

        meta = [c.__dict__ for c in self.chunks]
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        print("✓ Vector DB Saved (FAISS + metadata)")

    def load_vector_db(self, index_path="vectors.index", meta_path="chunks.json"):
        if not os.path.exists(index_path) or not os.path.exists(meta_path):
            print("No existing vector DB found → starting fresh.")
            return False

        self.index = faiss.read_index(index_path)

        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.chunks = [Chunk(**item) for item in data]

        self.embedding_dim = self.index.d

        print("✓ Vector DB Loaded (FAISS + metadata)")
        return True


    def clean_text(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def chunk_text(self, text: str) -> List[str]:
        text = self.clean_text(text)
        n = len(text)
        chunks, start = [], 0

        while start < n:
            end = min(n, start + self.chunk_size)
            chunks.append(text[start:end])
            if end == n:
                break
            start = end - self.chunk_overlap

        return chunks


    def embed_texts(self, texts: List[str]) -> np.ndarray:
        vectors = self.embedder.embed_documents(texts)
        return np.array(vectors, dtype="float32")


    def chat(self, system_msg: str, user_msg: str) -> str:
        res = self.groq.chat.completions.create(
            model=self.chat_model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2
        )
        return res.choices[0].message.content.strip()


    def web_search(self, query: str, max_results: int = 8) -> List[Document]:
        result = self.tavily.search(
            query=query,
            max_results=max_results,
            include_raw_content=True
        )

        docs = []
        for r in result.get("results", []):
            text = self.clean_text(r.get("content", ""))
            if not text:
                continue

            docs.append(
                Document(
                    id=str(uuid.uuid4()),
                    url=r.get("url", ""),
                    title=r.get("title", ""),
                    text=text
                )
            )
        return docs


    def build_chunks(self, docs: List[Document]) -> List[Chunk]:
        all_chunks = []

        for doc in docs:
            for part in self.chunk_text(doc.text):
                all_chunks.append(
                    Chunk(
                        id=str(uuid.uuid4()),
                        doc_id=doc.id,
                        url=doc.url,
                        text=part
                    )
                )
        return all_chunks


    def add_to_vector_db(self, chunks: List[Chunk]):
        texts = [c.text for c in chunks]
        embeddings = self.embed_texts(texts)

        if self.index is None:
            self.embedding_dim = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(self.embedding_dim)

        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)

        self.chunks.extend(chunks)


        self.save_vector_db()

    def retrieve(self, query: str) -> List[Tuple[Chunk, float]]:
        q_emb = self.embed_texts([query])
        faiss.normalize_L2(q_emb)

        scores, indices = self.index.search(q_emb, self.top_k)
        results = []

        for idx, sc in zip(indices[0], scores[0]):
            if idx != -1:
                results.append((self.chunks[idx], float(sc)))

        return results


    def evidence_agent(self, question: str, retrieved):
        ctx = ""
        for i, (chunk, score) in enumerate(retrieved, start=1):
            ctx += f"[{i}] score={score:.3f} url={chunk.url}\n{chunk.text}\n\n"

        sys = """You are an Evidence Agent.
Extract ONLY factual statements found in the context.
Each fact must include the source number + URL.
No hallucinations."""

        user = f"""Question: {question}

Context:
{ctx}

Extract numbered facts:
1. fact (source: [id], url)
"""
        return self.chat(sys, user)

    def analysis_agent(self, question: str, evidence: str) -> str:
        sys = """You are an Analysis Agent.
Use ONLY provided evidence.
Find patterns, trends, opportunities, risks."""

        user = f"""Question: {question}

Evidence:
{evidence}

Provide structured analysis:
- Patterns
- Trends
- Opportunities
- Risks
- Metrics
"""

        return self.chat(sys, user)

    def writer_agent(self, question: str, evidence: str, analysis: str) -> str:
        sys = """You are a research report writer.
Use simple English.
Base everything ONLY on given evidence + analysis."""

        user = f"""
Write a final report.

Question: {question}

Evidence:
{evidence}

Analysis:
{analysis}

Sections:
1. Executive Summary
2. Key Findings
3. Opportunities
4. Risks
5. Conclusion
6. References (URLs)
"""

        return self.chat(sys, user)


    def run(self, question: str) -> str:

        docs = self.web_search(question)
        if not docs:
            return "No documents found."

        chunks = self.build_chunks(docs)
        self.add_to_vector_db(chunks)

        retrieved = self.retrieve(question)
        if not retrieved:
            return "No relevant chunks found."

        evidence = self.evidence_agent(question, retrieved)
        analysis = self.analysis_agent(question, evidence)
        report = self.writer_agent(question, evidence, analysis)

        return report



if __name__ == "__main__":
    agent = AutonomousResearchAnalystGroq()
    question = "Analyse Microsoft's AI strategy."
    output = agent.run(question)
    print("\n===== FINAL REPORT =====\n")
    print(output)

