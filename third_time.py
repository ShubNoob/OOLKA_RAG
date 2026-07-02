
import os
import sys
import warnings
from typing_extensions import TypedDict
from dotenv import load_dotenv
import chromadb

# Silence harmless macOS/version warnings to keep the terminal completely clean
warnings.filterwarnings("ignore")

print("==========================================================")
print("🎬 Waking up the Multi-Agent Script Studio...")
print("==========================================================")
print("📡 Connecting to NVIDIA servers...")

# LangChain & NVIDIA Imports
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from langchain_chroma import Chroma
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END

# ==========================================
# 1. DEFINE THE STATE MEMORY
# ==========================================
class ScriptState(TypedDict):
    query: str
    internal_context: str
    web_context: str
    current_draft: str
    critique: str
    loop_count: int

# ==========================================
# 2. INITIALIZE GLOBAL AI MODELS
# ==========================================
load_dotenv()
if not os.getenv("NVIDIA_API_KEY"):
    print("❌ Error: NVIDIA_API_KEY is missing from your .env file!")
    sys.exit(1)

# The Writer (Creative Heavyweight)
writer_llm = ChatNVIDIA(
    model="nvidia/nemotron-3-super-120b-a12b",
    temperature=0.7,
    max_completion_tokens=16384,
    reasoning_budget=1024, 
    chat_template_kwargs={"enable_thinking": True},
)

# The Director (Strict Reviewer)
reviewer_llm = ChatNVIDIA(
    model="meta/llama-3.1-70b-instruct",
    temperature=0.1, # Dropped to 0.1 for maximum precision on guardrails
    max_completion_tokens=4096,
)
print("✅ Server connection established. Models ready.")

# ==========================================
# 3. DEFINE THE AGENTS (Nodes)
# ==========================================

def researcher_node(state: ScriptState):
    """Fetches RAG data and Web data before any writing begins."""
    print(f"\n🕵️‍♂️ [AGENT 1: RESEARCHER] Gathering data for: '{state['query']}'...")
    
    embeddings = NVIDIAEmbeddings(model="nvidia/nv-embed-v1")
    chroma_client = chromadb.PersistentClient(path="./chroma-data")
    vector_store = Chroma(
        client=chroma_client,
        collection_name="script_knowledge_base",
        embedding_function=embeddings,
    )
    
    # Internal Baseline Guardrails Data
    retriever = vector_store.as_retriever(search_kwargs={"k": 10})
    docs = retriever.invoke(state['query'])
    internal_ctx = "\n---\n".join([doc.page_content.strip() for doc in docs]) if docs else "No internal data found."
    
    # Web Trend Data
    try:
        web_ctx = DuckDuckGoSearchRun().run(f"trending viral hooks for {state['query']}")
    except:
        web_ctx = "No live trends available."
        
    return {"internal_context": internal_ctx, "web_context": web_ctx, "loop_count": 0}


def writer_node(state: ScriptState):
    """Handles initial generation and iterative polishing using internal_context as absolute guardrails."""
    current_loop = state.get("loop_count", 0)
    
    # --- SCENARIO A: FIRST DRAFT (Loop 0) ---
    if current_loop == 0:
        print("✍️ [AGENT 2: WRITER] Drafting initial 60-second script...")
        template = """You are an elite short-form video scriptwriter. Your absolute constraint is to write a script that takes exactly 50-60 seconds to read aloud (130 to 150 words TOTAL).

        🚨 SUPREME GUARDRAILS (INTERNAL CONTEXT):
        You MUST strictly follow these brand guidelines, tone structures, and product constraints. They are completely non-negotiable:
        {internal_context}

        STRICT WORD BUDGET PER PILLAR:
        1. [HOOK] (0-5s):  Immediate punchy opener. No corporate filler.
        2. [STORY] (15-45s):  High-tension emotional friction.
        3. BRIDGE (45-48s):  Connects the story to the product.
        4. [PRODUCT] (48-55s): Organic resolution matching internal database specs perfectly.

        FORMAT: Use minimal visual notes. Focus 100% on natural human dialogue, using contractions (it's, don't). Separate [VISUAL] and [AUDIO]. Never use corporate marketing fluff.

        WEB TRENDS TRICKS: {web_context}
        USER TOPIC: {query}
        
        Write the script honoring all supreme guardrails now:
        """
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | writer_llm | StrOutputParser()
        
        # Pass the entire state to guarantee no context variables are lost
        draft = chain.invoke(state)
        return {"current_draft": draft, "loop_count": 1}
        
    # --- SCENARIO B: REVISION DRAFT (Loop 1 and Loop 2) ---
    else:
        print(f"🔧 [AGENT 2: WRITER] Refining script (Refinement Loop {current_loop})...")
        template = """You are now acting as the Script Editor. Your task is to apply the Director's critique to upgrade the script while locking down the internal context rules.

        🚨 SUPREME GUARDRAILS (INTERNAL CONTEXT - DO NOT DEVIATE):
        The original product specifications, tone requirements, and architecture rules below are completely IMMUTABLE. You are forbidden from changing or generalizing them:
        {internal_context}

        CRITICAL REWRITE CONSTRAINTS:
        - Keep the 4-pillar structure intact.
        - Keep the overall length strictly under 60 seconds (130-150 words absolute maximum across all spoken audio).
        - Optimize *only* the phrasing, conversational flow, and story pacing to satisfy the Director's complaints without breaking the guardrails above.

        DIRECTOR'S CRITIQUE:
        {critique}
        
        PREVIOUS DRAFT:
        {current_draft}
        
        Generate the revised, guardrail-compliant 60-second script:
        """
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | writer_llm | StrOutputParser()
        
        # Pass the entire state to guarantee no context variables are lost
        revised_draft = chain.invoke(state)
        return {"current_draft": revised_draft, "loop_count": current_loop + 1}


def director_node(state: ScriptState):
    """Critiques the draft strictly checking if it violated the internal context guardrails or length limits."""
    print("\n🧐 [AGENT 3: DIRECTOR] Guarding tone guidelines and enforcing 60-second constraints...")
    
    template = """You are a meticulous commercial Script Director. Your job is to audit the script draft to ensure it has not drifted away from the internal rules or bloated in length.

    🚨 MANDATORY GUARDRAILS TO CHECK AGAINST:
    {internal_context}

    CRITICAL EVALUATION CRITERIA:
    1. GUARDRAIL CHECK: Did the draft drop, alter, or generalize any product features or tone rules defined in the internal context above? If it drifted, reject it.
    2. TIMING & LENGTH CHECK: Count the words in the spoken audio tracks. If it exceeds 150 words total, reject it instantly.
    3. FLUFF CHECK: Does it use buzzwords like "seamless", "revolutionize", or "ecosystem"? If yes, reject it.

    CURRENT DRAFT TO AUDIT:
    {current_draft}

    OUTPUT INSTRUCTIONS:
    - If the script perfectly hits the internal guardrails, preserves product accuracy, and stays under 60 seconds, reply with exactly one word: APPROVED
    - If it fails, provide explicit corrections. Separate your notes clearly into:
      - [GUARDRAIL VIOLATIONS]: Highlight what internal context constraints were missed or altered.
      - [IMPROVE STORY & WORDINGS]: Provide ideas to sharpen phrasing or human flow.
    
    Critique:
    """
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | reviewer_llm | StrOutputParser()
    
    # Pass the entire state to ensure 'internal_context' and 'current_draft' clear perfectly
    critique = chain.invoke(state).strip()
    
    if "APPROVED" in critique.upper()[:15]:
        print("✅ [AGENT 3: DIRECTOR] Script matches internal guardrails perfectly and is APPROVED!")
        return {"critique": "APPROVED"}
    else:
        print("⚠️ [AGENT 3: DIRECTOR] Guardrail or length violation detected. Sending back for edit.")
        return {"critique": critique}

# ==========================================
# 4. THE ROUTER (Traffic Controller)
# ==========================================
def routing_logic(state: ScriptState):
    """Decides if we are done or need another loop."""
    current_loop = state.get('loop_count', 0)
    print(f"🚦 [ROUTER CHECK] Evaluation tracking. Completed Loop: {current_loop - 1}/2")

    if state['critique'] == "APPROVED":
        print("🛑 [ROUTER] Script approved by Director. Exiting workflow.")
        return "end"
    elif current_loop >= 3:
        print("\n🛑 [ROUTER] Max allowed refinements reached (2). Forcing exit to guarantee final delivery.")
        return "end"
    else:
        print(f"🔄 [ROUTER] Routing back to Writer for Loop {current_loop} rewrite...")
        return "rewrite"

# ==========================================
# 5. ASSEMBLE THE GRAPH
# ==========================================
workflow = StateGraph(ScriptState)

workflow.add_node("Researcher", researcher_node)
workflow.add_node("Writer", writer_node)
workflow.add_node("Director", director_node)

workflow.set_entry_point("Researcher")
workflow.add_edge("Researcher", "Writer")
workflow.add_edge("Writer", "Director")

workflow.add_conditional_edges(
    "Director",           
    routing_logic,        
    {
        "rewrite": "Writer", 
        "end": END           
    }
)
multi_agent_system = workflow.compile()

# ==========================================
# 6. EXECUTION SCRIPT
# ==========================================
if __name__ == "__main__":
    print("==========================================================")
    print("🎬 Welcome to the Multi-Agent Script Generation Studio!")
    print("==========================================================")
    print("📡 Ready for incoming queries. Type 'exit' or 'quit' to stop.\n")
    
    while True:
        # Prompt the user for an input query directly in the terminal
        user_input = input("🎤 Enter script topic/query: ").strip()
        
        if not user_input:
            continue
            
        if user_input.lower() in ["exit", "quit"]:
            print("\n👋 Shutting down the script studio. Goodbye!")
            break
            
        # Initialize standard state reset for a completely fresh run
        initial_state = {
            "query": user_input,
            "internal_context": "",
            "web_context": "",
            "current_draft": "",
            "critique": "",
            "loop_count": 0
        }
        
        print("\n⚙️ System initiated. Activating agents...")
        try:
            # Execute workflow using engine-level fallback protection
            final_state = multi_agent_system.invoke(initial_state, config={"recursion_limit": 10})
            final_script = final_state["current_draft"]
            
            print("\n================= FINAL COMPILED SCRIPT =================")
            print(final_script)
            print("=========================================================\n")
        except Exception as e:
            print(f"\n❌ Pipeline failed to process request: {e}\n")