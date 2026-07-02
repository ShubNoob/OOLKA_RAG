import os
import sys
import time
from typing_extensions import TypedDict
from dotenv import load_dotenv
import chromadb

# LangChain & NVIDIA Imports
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from langchain_chroma import Chroma
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# LangGraph Imports
from langgraph.graph import StateGraph, END



# --- ADD THESE THREE LINES ---
print("🚀 Script initiated! Waking up...")
print("📡 Connecting to NVIDIA servers to verify models. Please wait, this may take 15-30 seconds if the server is busy...")

# ==========================================
# 1. DEFINE THE STATE (The Shared Memory)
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
    print("❌ Error: NVIDIA_API_KEY is missing!")
    sys.exit(1)

# The Creative Engine (Nemotron-3)
writer_llm = ChatNVIDIA(
    model="nvidia/nemotron-3-super-120b-a12b",
    temperature=0.5,
    max_completion_tokens=16384,
    reasoning_budget=1024, 
    chat_template_kwargs={"enable_thinking": True},
)

# The Strict Reviewer (Llama 3.1 - Split cluster optimization to avoid 503s)
reviewer_llm = ChatNVIDIA(
    model="meta/llama-3.1-70b-instruct",
    temperature=0.3,
    max_completion_tokens=4096,
)

# ==========================================
# 3. DEFINE THE AGENT FUNCTIONS (Nodes)
# ==========================================

def data_gatherer_node(state: ScriptState):
    """Fetches RAG data and Web data before any writing begins."""
    print(f"\n🕵️‍♂️ [AGENT 1: RESEARCHER] Gathering data for: '{state['query']}'")
    
    embeddings = NVIDIAEmbeddings(model="nvidia/nv-embed-v1")
    chroma_client = chromadb.PersistentClient(path="/Users/hpffilms/Desktop/OOLKA_TAKE_3/chroma-data")
    vector_store = Chroma(
        client=chroma_client,
        collection_name="script_knowledge_base",
        embedding_function=embeddings,
    )
    
    # Get internal baseline data
    retriever = vector_store.as_retriever(search_kwargs={"k": 10})
    docs = retriever.invoke(state['query'])
    internal_ctx = "\n---\n".join([doc.page_content.strip() for doc in docs]) if docs else "No internal data."
    
    # Get web viral trend hooks
    print("🌐 [AGENT 1: RESEARCHER] Checking live web trends...")
    try:
        web_ctx = DuckDuckGoSearchRun().run(f"trending viral hooks for {state['query']}")
    except:
        web_ctx = "No live trends available."
        
    return {"internal_context": internal_ctx, "web_context": web_ctx, "loop_count": 0}


def writer_node(state: ScriptState):
    """Acts as both the initial writer and the iterative editor based on the loop count."""
    current_loop = state.get("loop_count", 0)
    
    # --- SCENARIO A: FIRST DRAFT (Loop 0) ---
    if current_loop == 0:
        print("✍️ [AGENT 2: WRITER] Drafting the initial 60-second script...")
        template = """You are an elite short-form video scriptwriter. Your absolute constraint is to write a script that takes exactly 50-60 seconds to read aloud. 
        A 60-second script must be between 130 to 150 words TOTAL. Do not exceed this limit.

        STRICT WORD BUDGET PER PILLAR:
        1. [HOOK] (0-5s): Max 15 words. Immediate punchy verbal opener. No intros or self-mentions.
        2. [COMMUNICATION] (5-15s): Max 25 words. Core realization or thesis statement.
        3. [STORY] (15-45s): Max 70 words. High-tension relational friction or raw dialogue monologue.
        4. [PRODUCT] (45-60s): Max 30 words. Clean organic product resolution and a low-friction CTA.

        FORMAT: Use minimal visual notes. Focus 100% on exceptional human dialogue, natural pacing, and natural contractions (it's, don't, you're). Separate [VISUAL] and [AUDIO].

        INTERNAL RULES: {internal_context}
        WEB TRENDS: {web_context}
        USER PROMPT: {query}
        
        Write the high-retention script now:
        """
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | writer_llm | StrOutputParser()
        draft = chain.invoke(state)
        
        # Advance loop_count to 1 so the next visit switches over to the revision block
        return {"current_draft": draft, "loop_count": 1}
        
    # --- SCENARIO B: REVISION DRAFT (Loop 1 and Loop 2) ---
    else:
        print(f"🔧 [AGENT 2: WRITER] Applying Director's feedback (Refinement Loop {current_loop})...")
        template = """You are now acting as the Script Editor. Your task is to apply the Director's critique to tighten the script. 
        You must maintain the 4-pillar structure, lock down the core product rules from your reference assets, but aggressively alter section wordings or narrative pace to fix the critique.

        STRICT REWRITE RULES:
        - Do NOT alter the underlying tone or product integration boundaries. Treat them as absolute baselines.
        - Focus 100% of your effort on making the dialogue punchier, human, and conversational.
        - Ensure it reads in under 60 seconds (130-150 words absolute maximum total across all spoken audio).

        ORIGINAL REFERENCE DATA:
        {internal_context}

        DIRECTOR'S CRITIQUE:
        {critique}
        
        PREVIOUS DRAFT:
        {current_draft}
        
        Generate the revised, ultra-optimized 60-second script:
        """
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | writer_llm | StrOutputParser()
        revised_draft = chain.invoke(state)
        
        # Increment the iteration state tracker for the next review stage
        return {"current_draft": revised_draft, "loop_count": current_loop + 1}


def reviewer_node(state: ScriptState):
    """Critiques the draft. Flags and rejects any script breaking tone boundaries or length caps."""
    print("\n🧐 [AGENT 3: DIRECTOR] Guarding tone, checking length, and reviewing story depth...")
    
    template = """You are a meticulous commercial Script Director. Review the script draft below. 
    Your primary job is to ensure the script matches the exact tone/product rules from the references, while staying under the strict 60-second (150-word) limit.

    CRITICAL EVALUATION CRITERIA:
    1. TIMING & LENGTH CHECK: Count the words in the spoken audio tracks. If it feels longer than 60 seconds (more than 150 words total), you MUST reject it.
    2. TONE & PRODUCT CHECK: Does this match the language style and product positioning found in the reference data? If it uses AI fluff words ("seamless", "revolutionize"), reject it.
    3. DIALOGUE CHECK: Is the wording natural and highly emotional?

    ---
    REFERENCE DATA (Tone/Product Baseline):
    {internal_context}

    ---
    CURRENT DRAFT:
    {current_draft}

    ---
    OUTPUT INSTRUCTIONS:
    - If the script perfectly hits the required tone, preserves product accuracy, and safely fits under the 60-second limit, reply with exactly one word: APPROVED
    - If it has flaws, is too verbose, or wanders off-tone, provide highly specific editing notes. Separate your notes into [KEEP IMMUTABLE] guidelines and [IMPROVE STORY & WORDINGS] targets.
    
    Critique:
    """
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | reviewer_llm | StrOutputParser()
    
    # FIXED: Explicitly providing both expected inputs to clear the KeyError
    critique = chain.invoke({
        "current_draft": state['current_draft'],
        "internal_context": state['internal_context']
    }).strip()
    
    if "APPROVED" in critique.upper():
        print("✅ [AGENT 3: DIRECTOR] The script is approved within pacing and tone constraints!")
        return {"critique": "APPROVED"}
    else:
        print(f"⚠️ [AGENT 3: DIRECTOR] Changes requested. Routing feedback to Writer.")
        return {"critique": critique}

# ==========================================
# 4. DEFINE THE ROUTER (The Workflow Logic)
# ==========================================
def review_router(state: ScriptState):
    """Decides whether to end the process or loop back to the Writer."""
    current_loop = state.get('loop_count', 0)
    print(f"🚦 [ROUTER CHECK] Review evaluation. State Tracking Counter: Loop {current_loop - 1} finished.")

    # Hard gate: Exit immediately if approved OR if