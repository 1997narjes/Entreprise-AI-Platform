from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage
import operator
import os
from dotenv import load_dotenv
from tools import tools

load_dotenv()

# ===== 1. LLM =====
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
).bind_tools(tools)

# ===== 2. STATE =====
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]

# ===== 3. NODES =====
def agent_node(state: AgentState):
    """Main agent that decides what to do"""
    messages = state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}

def should_continue(state: AgentState):
    """Decide if we should use tools or finish"""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END

# ===== 4. GRAPH =====
def create_agent():
    tool_node = ToolNode(tools)
    
    graph = StateGraph(AgentState)
    
    # Add nodes
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    
    # Add edges
    graph.set_entry_point("agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", END: END}
    )
    graph.add_edge("tools", "agent")
    
    return graph.compile()

agent = create_agent()

# ===== 5. RUN =====
def run_agent(query: str) -> str:
    """Run the enterprise AI agent"""
    result = agent.invoke({
        "messages": [HumanMessage(content=query)]
    })
    return result["messages"][-1].content

# ===== 6. CHATBOT =====
if __name__ == "__main__":
    print("=" * 55)
    print("🤖 Enterprise AI Platform — LangGraph Agent")
    print("=" * 55)
    print("Examples:")
    print("- What are your pricing plans?")
    print("- Calculate ROI for Professional plan")
    print("- Analyze requirements for a bank chatbot")
    print("- quit\n")

    while True:
        query = input("👤 You: ").strip()
        if query.lower() == "quit":
            break
        if not query:
            continue
        print(f"\n🤖 Agent: {run_agent(query)}\n")
        print("-" * 55)