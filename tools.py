from langchain_groq import ChatGroq
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.tools import tool
import os
from dotenv import load_dotenv

load_dotenv()

# ===== KNOWLEDGE BASE =====
knowledge_base = """
ENTERPRISE AI PLATFORM — Documentation

PRODUITS:
- AI Workflow Automation: Automatise les processus métier avec des agents IA
- RAG Knowledge Base: Base de connaissances intelligente pour les entreprises
- Multi-Agent Orchestration: Coordination d'agents IA pour tâches complexes
- API Integration Hub: Intégration avec systèmes existants via REST APIs

PRICING:
- Starter Plan: $99/mois — 1 agent, 10K requêtes
- Professional Plan: $299/mois — 5 agents, 100K requêtes
- Enterprise Plan: $999/mois — agents illimités, requêtes illimitées
- Custom Plan: Sur devis — solutions sur mesure

SUPPORT:
- Documentation: docs.rivvun.ai
- Email: support@rivvun.ai
- Response time: 24h Starter, 4h Pro, 1h Enterprise
- Onboarding: 2 semaines pour Enterprise

TECHNICAL SPECS:
- Models: GPT-4, Claude, Llama 3.3
- Vector DB: ChromaDB, Pinecone, Weaviate
- Frameworks: LangChain, LangGraph, CrewAI
- Deployment: AWS, Azure, GCP, On-premise
"""

# ===== RAG SETUP =====
def setup_rag():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    chunks = splitter.create_documents([knowledge_base])
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = Chroma.from_documents(chunks, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 3})

retriever = setup_rag()

# ===== TOOLS =====

@tool
def rag_search(query: str) -> str:
    """Search the enterprise knowledge base for 
    information about products, pricing, and support."""
    docs = retriever.invoke(query)
    if not docs:
        return "No information found in knowledge base."
    return "\n".join([d.page_content for d in docs])

@tool
def calculate(expression: str) -> str:
    """Calculate mathematical expressions. 
    Use for pricing calculations and ROI."""
    try:
        result = eval(expression)
        return f"Result: {result}"
    except:
        return "Invalid expression"

@tool
def analyze_requirements(requirements: str) -> str:
    """Analyze client requirements and recommend 
    the best AI solution and plan."""
    response = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model="llama-3.3-70b-versatile"
    ).invoke(f"""You are an enterprise AI consultant.
Analyze these requirements and recommend a solution:

Requirements: {requirements}

Provide:
1. Recommended plan
2. Key features needed
3. Implementation timeline
4. Expected ROI""")
    return response.content

tools = [rag_search, calculate, analyze_requirements]