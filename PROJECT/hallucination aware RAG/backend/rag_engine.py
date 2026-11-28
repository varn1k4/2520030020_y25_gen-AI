import os, io, json, re
from typing import List
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

class RAGEngine:
    def __init__(self):
        self.model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.embedder = SentenceTransformer(self.model_name)
        self.index = None
        self.chunks = []
        self.sources = []
        self.llm = None
        api_key = os.getenv("GOOGLE_API_KEY")
        if api_key:
            self.llm = ChatGoogleGenerativeAI(
                model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
                google_api_key=api_key,
                temperature=0.1
            )

    def _split(self, text):
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
        return splitter.split_text(text)

    def add_pdfs(self, uploaded_files):
        added = 0
        for file in uploaded_files:
            if not file.filename.lower().endswith(".pdf"):
                continue
            reader = PdfReader(io.BytesIO(file.read()))
            text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
            if not text:
                continue
            for chunk in self._split(text):
                self.chunks.append(chunk)
                self.sources.append(file.filename)
                added += 1
        if not self.chunks:
            return {"message": "No readable PDF text was found. Try a text-based PDF.", "chunks_added": 0}
        vectors = self.embedder.encode(self.chunks, convert_to_numpy=True, normalize_embeddings=True)
        vectors = np.asarray(vectors, dtype="float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        return {"message": "Documents processed successfully.", "chunks_added": added, "total_chunks": len(self.chunks)}

    def _retrieve(self, question, k=4):
        if self.index is None or not self.chunks:
            raise ValueError("Upload at least one readable PDF before asking a question.")
        q = self.embedder.encode([question], convert_to_numpy=True, normalize_embeddings=True)
        scores, ids = self.index.search(np.asarray(q, dtype="float32"), min(k, len(self.chunks)))
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx >= 0:
                results.append({"text": self.chunks[idx], "source": self.sources[idx], "score": float(score)})
        return results

    def _invoke(self, system, user):
        if not self.llm:
            raise ValueError("GOOGLE_API_KEY is missing. Add your Gemini API key to the .env file.")
        response = self.llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        return response.content if isinstance(response.content, str) else str(response.content)

    def answer(self, question):
        retrieved = self._retrieve(question)
        context = "\n\n".join(
            f"[Source: {r['source']} | relevance: {r['score']:.3f}]\n{r['text']}" for r in retrieved
        )
        draft = self._invoke(
            "Answer only using the supplied evidence. If evidence is insufficient, say so. Do not invent facts. Cite source filenames in the answer.",
            f"QUESTION:\n{question}\n\nEVIDENCE:\n{context}"
        )
        verification_prompt = """
You are an evidence verifier. Split the answer into factual claims and assess each only against the evidence.
Return ONLY valid JSON in this exact shape:
{"claims":[{"claim":"...", "status":"supported|contradicted|insufficiently_supported", "evidence":"short evidence explanation", "source":"filename or none"}],
 "overall":"supported|partially_supported|not_supported"}
Do not treat unsupported as contradicted.
"""
        raw = self._invoke(verification_prompt, f"ANSWER:\n{draft}\n\nEVIDENCE:\n{context}")
        try:
            cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
            verification = json.loads(cleaned)
        except Exception:
            verification = {"claims": [], "overall": "verification_parse_error", "raw_verification": raw}

        statuses = [c.get("status") for c in verification.get("claims", [])]
        if any(s in ("contradicted", "insufficiently_supported") for s in statuses):
            corrected = self._invoke(
                "Revise the answer using ONLY the evidence. Remove or qualify claims that are contradicted or insufficiently supported. If evidence is inadequate, clearly state that. Include source filenames.",
                f"QUESTION:\n{question}\n\nORIGINAL ANSWER:\n{draft}\n\nVERIFICATION:\n{json.dumps(verification)}\n\nEVIDENCE:\n{context}"
            )
        else:
            corrected = draft

        return {
            "question": question,
            "answer": corrected,
            "initial_answer": draft,
            "verification": verification,
            "sources": [{"filename": r["source"], "relevance": round(r["score"], 3)} for r in retrieved]
        }
