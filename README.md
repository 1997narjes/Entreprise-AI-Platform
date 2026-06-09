# 🤖 Enterprise AI Platform
## LangGraph + LangChain + RAG + FastAPI + Groq

Production-grade enterprise AI platform with autonomous 
agents, RAG pipelines, and REST API.

## 🏗️ Architecture
User → FastAPI → LangGraph Agent → Tools → ChromaDB RAG
↓
Groq (Llama 3.3)

## 🔧 Tech Stack
- *Orchestration:* LangGraph, LangChain
- *LLM:* Groq (Llama 3.3-70b)
- *Vector DB:* ChromaDB + HuggingFace Embeddings
- *API:* FastAPI + Uvicorn
- *Tools:* RAG Search, Calculator, Requirements Analyzer

## ✨ Features
- Autonomous AI agent with tool calling
- RAG pipeline for enterprise knowledge base
- Requirements analysis and ROI calculation
- REST API with Swagger documentation
- State management with LangGraph

## 📦 Installation
pip install langgraph langchain-groq langchain-community
chromadb sentence-transformers fastapi uvicorn
python-dotenv nest_asyncio

## ⚙️ Configuration
Create .env:
GROQ_API_KEY=your_groq_key_here

## ▶️ Usage

### Chatbot mode:
python main.py

### API mode:
python api.py
→ http://localhost:8000
→ http://localhost:8000/docs

## 🔌 API Endpoints
- GET  /        → Platform info
- GET  /health  → Health check
- POST /chat    → Query the AI agent

## 💬 Example queries
- "What are your pricing plans?"
- "Calculate ROI for Professional plan x 12 months"
- "Analyze requirements for a bank chatbot with 50k users"

## 🤖 Agent Tools
1. rag_search — searches enterprise knowledge base
2. calculate — handles mathematical calculations
3. analyze_requirements — analyzes client needs & ROI
