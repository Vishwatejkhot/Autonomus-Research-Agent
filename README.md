
# 📘 Autonomous Research Analyst (Groq + FAISS + BGE + Tavily)

## 🚀 Overview
The **Autonomous Research Analyst** is an intelligent research pipeline that automatically:
1. Understands a user query  
2. Searches the internet with Tavily  
3. Retrieves knowledge from local PDF research papers  
4. Converts documents into vector embeddings  
5. Uses Groq LLaMA-3 for reasoning  
6. Extracts factual evidence  
7. Performs analytical reasoning  
8. Generates a professional research report  

Built using **RAG + multi-agent reasoning** in a single clean class.

---

## 🧠 Features
- Hybrid RAG (PDF + Web Search)
- Fast inference with **Groq**
- HuggingFace **BGE embeddings**
- FAISS vector database
- Multi-Agent pipeline:
  - Evidence Agent  
  - Analysis Agent  
  - Writer Agent  

---

## 📁 Project Structure
```
Autonomous-Research-Analyst/
│
├── autonomous_research_groq.py
├── Research_Paper/
├── vector_store.index
├── README.md
└── .env
```

---

## 🔧 Installation
```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install groq tavily-python faiss-cpu python-dotenv langchain-community langchain-text-splitters langchain-huggingface pypdf
```

### Add `.env`
```
GROQ_API_KEY=your_key
TAVILY_API_KEY=your_key
```

---

## 📄 Usage
```bash
python autonomous_research_groq.py
```

Programmatic usage:

```python
from autonomous_research_groq import AutonomousResearchAnalystGroq

agent = AutonomousResearchAnalystGroq()
report = agent.run("Analyse Microsoft's AI strategy.")
print(report)
```

---

## 🔍 Pipeline Steps
1. Load/build FAISS vector DB from PDFs  
2. Tavily web search  
3. Evidence extraction  
4. Analytical reasoning  
5. Report generation  

---

## 🧩 Technologies
- Groq LLaMA-3.1-70B  
- HuggingFace BGE-small  
- FAISS  
- Tavily Search  
- LangChain PDF Loader & Text Splitter  

---

## 📜 License
MIT License.

---

## 🎯 Author
Built by **Vishwatej Khot**.
