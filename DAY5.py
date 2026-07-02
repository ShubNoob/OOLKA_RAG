import os
import sys
import json
import csv
import warnings
import time
from typing import TypedDict, Dict, Any
from dotenv import load_dotenv
import chromadb

# Silence harmless warnings to keep the terminal output crisp
warnings.filterwarnings("ignore")

# LangChain & NVIDIA AI Foundation Endpoints
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from langchain_chroma import Chroma
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

# ==========================================
# CONSTANTS & PRE-FED PRODUCT PARAMETERS
# ==========================================
CHROMA_DB_PATH = "/Users/hpffilms/Desktop/OOLKA_TAKE_3/DATA"
COLLECTION_NAME = "script_knowledge_base"
MAX_RETRY_LOOPS = 2

# Local Asset Paths
DOC_1_PATH = "/Users/hpffilms/Desktop/OOLKA_TAKE_3/DATA/PRODUCT/Oolka_Requirement Doc (1).docx.txt" 
DOC_2_PATH = "/Users/hpffilms/Desktop/OOLKA_TAKE_3/DATA/PRODUCT/Oolka_Requirement Doc (2).docx.txt"
CSV_PATH = "/Users/hpffilms/Desktop/OOLKA_TAKE_3/DATA/PRODUCT/oolkapersonas - oolkapersonas.csv"

PRE_FED_PRODUCT_INFO = """
1.  "credit score improvement tips 2026 trending videos"
2.  "ghost loans identity theft credit score drop"
3.  "dealing with loan recovery agent harassment India 2026"
4.  "solving issues regarding credit score drop"
"""

# ==========================================
# 1. STATE MACHINE INTERFACE DEFINITION
# ==========================================
class AgentState(TypedDict):
    user_query: str
    internal_context: str
    web_ideas: str
    web_product_intel: str
    csv_data_string: str
    full_oolka_doc_1: str
    full_oolka_doc_2: str
    director_brief: str
    final_script: str
    reviewer_feedback: str
    iterations: int
    is_approved: bool

# ==========================================
# 2. STATE MACHINE NODES (THE AGENTS)
# ==========================================

def research_node(state: AgentState) -> Dict[str, Any]:
    """Step 1: Pulls internal assets, local files, and fires web queries."""
    print("\n🔍 [NODE: RESEARCHER] Mining internal databases & executing web lookups...")
    query = state["user_query"]
    
    # Load Local Files to pass globally into State
    try:
        with open(DOC_1_PATH, "r", encoding="utf-8") as f: doc_1 = f.read()
    except FileNotFoundError: doc_1 = "Doc 1 missing."
    try:
        with open(DOC_2_PATH, "r", encoding="utf-8") as f: doc_2 = f.read()
    except FileNotFoundError: doc_2 = "Doc 2 missing."
    try:
        with open(CSV_PATH, mode='r', encoding='utf-8') as f:
            csv_data = "\n".join([" | ".join(row) for row in csv.reader(f)])
    except FileNotFoundError: csv_data = "CSV missing."

    # Load ChromaDB Context
    embeddings = NVIDIAEmbeddings(model="nvidia/nv-embed-v1")
    if not os.path.exists(CHROMA_DB_PATH):
        internal_context = "No internal client context source material provided."
    else:
        chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        vector_store = Chroma(
            client=chroma_client,
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
        )
        retriever = vector_store.as_retriever(search_kwargs={"k": 5})
        retrieved_docs = retriever.invoke(query)
        internal_context = "\n---\n".join([doc.page_content.strip() for doc in retrieved_docs])
    
    # Web Lookups
    web_search = DuckDuckGoSearchRun()
    print("🌐 [RESEARCHER] Running Web Search 1: Viral Script Angles...")
    try: web_ideas = web_search.run(query)
    except Exception: web_ideas = "Fallback: Trends lookup failed."

    print("🌐 [RESEARCHER] Running Web Search 2: Live Product Intel...")
    try: web_product_intel = web_search.run(f"search {PRE_FED_PRODUCT_INFO.strip()}")
    except Exception: web_product_intel = "Fallback: Product lookup failed."

    return {
        "internal_context": internal_context,
        "web_ideas": web_ideas,
        "web_product_intel": web_product_intel,
        "full_oolka_doc_1": doc_1,
        "full_oolka_doc_2": doc_2,
        "csv_data_string": csv_data,
        "iterations": 0,
        "reviewer_feedback": "First execution loop — no feedback yet."
    }

def director_node(state: AgentState) -> Dict[str, Any]:
    """Step 2: The Strategist. Defines the core communication and app integration (no creative)."""
    time.sleep(8)
    print("\n🎬 [NODE: DIRECTOR] Formulating Oolka Strategy & Core Message Blueprint...")
    
    llm = ChatNVIDIA(
        model="nvidia/nemotron-3-super-120b-a12b",
        temperature=0.3,
        max_completion_tokens=4096,
        reasoning_budget=2048,
        chat_template_kwargs={"enable_thinking": True}
    )

    template = """You are the Creative Director for Oolka. Your job is to set up the Writer for ad writting success. 
    You do NOT write the script. You do NOT invent characters, stories, or hooks. 

    You must write a strategic blueprint that dictates the exact Oolka communication, formatting rules, and product integration constraints based on the user's prompt and the Oolka requirement documents. The message must be VERY FUCKING CLEAR. No ambiguity.

    ---
    [INPUT DATA FOR SYNTHESIS]
    1. User Target Prompt: {user_query}
    2. Oolka Product Manual: {full_oolka_doc_1} \n {full_oolka_doc_2}
    3. Reviewer QC Feedback (If any): {reviewer_feedback}
    ---
    
    [OUTPUT FORMAT: THE STRATEGIC BRIEF]
    Structure your output EXACTLY like this:

    # 1. CORE OOLKA COMMUNICATION
    (What is the exact, unmissable message we are driving home regarding the user's query? What is the logical bridge from their problem to Oolka?)

    # 2. REQUIRED FORMAT
    (Instruct the Writer to use [VISUAL] and [AUDIO] blocks, keep it to 80-200 words, and mimic natural conversational tone).

    # 3. EXACT APP INTEGRATION POINTS
    (Detail exactly which Oolka features the Writer MUST include to solve the user's specific problem. Base this strictly on the Oolka Product Manual. Do not hallucinate features).
    """
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm
    
    response = chain.invoke(state)
    return {"director_brief": response.content}

def writer_node(state: AgentState) -> Dict[str, Any]:
    """Step 3: The Executor. Takes the strategy and invents the characters, hook, and story."""
    time.sleep(8)
    print("✍️ [NODE: WRITER] Inventing characters and executing the script...")
    
    llm = ChatNVIDIA(
        model="nvidia/nemotron-3-super-120b-a12b",
        temperature=0.8, # High temp for creative character/hook invention
        max_completion_tokens=4096,
        chat_template_kwargs={"enable_thinking": False}
    )

    template = """You are the Lead Scriptwriter for Oolka. Your Creative Director has given you a strategic blueprint outlining the communication goal and required app integrations. 

    YOUR CREATIVE RESPONSIBILITIES:
    - You must INVENT the specific Hook, Characters, Tone, and Story that delivers the Director's message based on the user's topic.
    - Write it natively for Oolka using high-retention, natural human dialogue.
    - Format strictly using [VISUAL] and [AUDIO] tags.
    - Keep the spoken dialogue strictly between 80 and 200 words.

    ---
    [USER TOPIC]: {user_query}

    [DIRECTOR'S STRATEGIC BLUEPRINT]:
    {director_brief}

    [STYLE/TONE REFERENCES]:
    {internal_context}
    ---
    
    CRITICAL COPYWRITING DIRECTIVES:
    1. THE HOOK IS KING: Drop the viewer right into the middle of the argument or realization.
    2. MASTERING HINGLISH: Use everyday urban Indian slang (Locha, Panga, Gadbad). Use contractions and sentence fragments.
    3. ANTI-BROCHURE RULE: Weave the required app features into a natural walkthrough. Do not list them like a robot.
    
    Write ONLY the final production script below:
    """
    
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm
    
    response = chain.invoke(state)
    return {"final_script": response.content}

def reviewer_node(state: AgentState) -> Dict[str, Any]:
    """Step 4: The QA Auditor. Verifies word count and app integrations."""
    print("⚖️ [NODE: REVIEWER] Evaluating final script against guardrails...")
    time.sleep(8)
    
    llm = ChatNVIDIA(
        model="nvidia/nemotron-3-super-120b-a12b",
        temperature=0.1,
        max_completion_tokens=2048,
        chat_template_kwargs={"enable_thinking": False}
    )

    template = """You are an uncompromising Quality Control (QC) Node. Audit the script against the unalterable guardrails below.

    [GUARDRAIL 1: LENGTH & PACING]
    - The total spoken [AUDIO] word count MUST be between 80 and 200 words. 

    [GUARDRAIL 2: PRODUCT & FEATURE FEASIBILITY]
    - The resolution must feature the Oolka App acting as the solution via real features found in the Product Documents. If it invents imaginary features, it fails.

    ---
    Generated Script: {final_script}
    ---
    
    CRITICAL COMPLIANCE OUTPUT RULE:
    You MUST output a single, raw JSON object. Do NOT wrap it in markdown block quotes (```json). 

    SCHEMA:
    {{
        "metrics": {{
            "total_word_count": <integer>,
            "guardrail_1_passed": <true_or_false>,
            "guardrail_2_passed": <true_or_false>
        }},
        "is_approved": <true_if_all_guardrails_are_true>,
        "actionable_feedback_for_director": "If approved, write 'APPROVED'. If false, write explicit instructions for the DIRECTOR on how to adjust the strategy to fix the failures."
    }}
    """
    
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm
    
    response = chain.invoke(state)
    content = response.content
    try:
        # Search for the FIRST occurrence of { ... }
        match = re.search(r'\{.*\}', content, re.DOTALL)
        if not match:
            raise ValueError("No JSON found")
            
        data = json.loads(match.group(0))
        is_approved = bool(data.get("is_approved", False))
        feedback = data.get("actionable_feedback_for_director", "No feedback.")
    except Exception as e:
        print(f"⚠️ [REVIEWER] Parse error. Raw output was: {content[:200]}")
        return {
            "is_approved": False, 
            "reviewer_feedback": f"Parser error: {str(e)}. Agent outputted conversation instead of JSON.",
            "iterations": state.get("iterations", 0) + 1
        }

    current_count = state.get("iterations", 0) + 1
    print(f"   -> Loop Iteration: {current_count}/{MAX_RETRY_LOOPS}")
    print(f"   -> Approved Status: {is_approved}")
    if not is_approved:
        print(f"   -> Critic Feedback: {feedback}")

    return {
        "is_approved": is_approved,
        "reviewer_feedback": feedback,
        "iterations": current_count
    }

# ==========================================
# 3. ROUTING & LOOP CONTROL PATTERN
# ==========================================
def evaluation_router(state: AgentState) -> str:
    """Routes back to the Director if QA fails."""
    if state["is_approved"]:
        print("\n🎉 [ROUTER] Script passed all QA checks. Finalizing output.")
        return "end"
    
    if state["iterations"] >= MAX_RETRY_LOOPS:
        print(f"\n🚨 [ROUTER] Max retries reached ({MAX_RETRY_LOOPS}). Forcing pipeline output.")
        return "end"
    
    print("\n🔁 [ROUTER] Rejection recorded. Sending notes back to the DIRECTOR...")
    return "rewrite"

# ==========================================
# 4. ARCHITECTURAL ASSEMBLY
# ==========================================
workflow = StateGraph(AgentState)

workflow.add_node("researcher", research_node)
workflow.add_node("director", director_node)
workflow.add_node("writer", writer_node)
workflow.add_node("reviewer", reviewer_node)

workflow.set_entry_point("researcher")
workflow.add_edge("researcher", "director")
workflow.add_edge("director", "writer")
workflow.add_edge("writer", "reviewer")

workflow.add_conditional_edges(
    "reviewer",
    evaluation_router,
    {
        "rewrite": "director", # Loops back to Director as requested
        "end": END
    }
)
multi_agent_system = workflow.compile()

# ==========================================
# 5. INTERACTIVE TERMINAL LOOP
# ==========================================
if __name__ == "__main__":
    print("==========================================================")
    print("🎬 Welcome to the Oolka Multi-Agent Studio!")
    print("==========================================================")
    print("📡 Ready for incoming queries. Type 'exit' to stop.\n")
    
    # Check for API Key before starting
    load_dotenv()
    if not os.getenv("NVIDIA_API_KEY"):
        print("❌ Error: NVIDIA_API_KEY environment parameter missing!")
        sys.exit(1)
        
    while True:
        user_input = input("🎤 Enter script topic/query: ").strip()
        
        if not user_input:
            continue
            
        if user_input.lower() in ["exit", "quit"]:
            print("\n👋 Shutting down the script studio. Goodbye!")
            break
            
        initial_payload = {
            "user_query": user_input,
            "internal_context": "",
            "web_ideas": "",
            "web_product_intel": "",
            "csv_data_string": "",
            "full_oolka_doc_1": "",
            "full_oolka_doc_2": "",
            "director_brief": "",
            "final_script": "",
            "reviewer_feedback": "",
            "iterations": 0,
            "is_approved": False,
        }
        
        print("\n⚙️ System initiated. Activating agents...")
        try:
            # Recursion limit safeguards the loop bounds
            final_state = multi_agent_system.invoke(initial_payload, config={"recursion_limit": 10})
            final_script = final_state["final_script"]
            
            print("\n================= FINAL PRODUCTION SCRIPT =================")
            print(final_script)
            print("===========================================================\n")
            
            output_dir = "OUTPUT"
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
                
            file_path = os.path.join(output_dir, "oolka_agency_script.txt")
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(final_script)
            print(f"💾 Script safely saved locally to: {file_path}\n")
            print("-" * 57)
            
        except Exception as e:
            print(f"\n❌ Pipeline failed to process request: {e}\n")