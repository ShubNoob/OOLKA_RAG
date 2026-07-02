import os
import sys
import json
import csv
from typing import TypedDict, Dict, Any
from dotenv import load_dotenv
import chromadb

# LangChain & NVIDIA AI Foundation Endpoints
from langchain_nvidia_ai_endpoints import ChatNVIDIA, NVIDIAEmbeddings
from langchain_chroma import Chroma
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

# ==========================================
# CONSTANTS & PRE-FED PRODUCT PARAMETERS
# ==========================================
CHROMA_DB_PATH = "/Users/hpffilms/Desktop/OOLKA_TAKE_3/chroma-data"
COLLECTION_NAME = "script_knowledge_base"
MAX_RETRY_LOOPS = 2

# This text is always injected into Web Search 2 so the agent knows exactly what product details to look up
PRE_FED_PRODUCT_INFO = """
1.  "credit score improvement tips 2026 trending videos"
2.  "ghost loans identity theft credit score drop news"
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
    director_brief: str
    final_script: str
    reviewer_feedback: str
    iterations: int
    is_approved: bool
    full_oolka_doc_1: str
    full_oolka_doc_2: str

# ==========================================
# 2. STATE MACHINE NODES (THE AGENTS)
# ==========================================

def research_node(state: AgentState) -> Dict[str, Any]:
    """Step 1: Pulls internal assets from local ChromaDB and fires distinct web queries."""
    print("\n🔍 [NODE: RESEARCHER] Mining internal database & executing web lookups...")
    query = state["user_query"]
    
    # Initialize NVIDIA Embeddings
    embeddings = NVIDIAEmbeddings(model="nvidia/nv-embed-v1")
    
    # Extract DB Data
    if not os.path.exists(CHROMA_DB_PATH):
        print(f"⚠️ Vector DB path {CHROMA_DB_PATH} missing. Continuing with empty internal context.")
        internal_context = "No internal client context source material provided."
    else:
        chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        vector_store = Chroma(
            client=chroma_client,
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
        )
        retriever = vector_store.as_retriever(search_kwargs={"k": 10})
        retrieved_docs = retriever.invoke(query)
        internal_context = "\n---\n".join([doc.page_content.strip() for doc in retrieved_docs])
    
    web_search = DuckDuckGoSearchRun()
    
    # Web Search 1: Creative angles/viral ideas relative to prompt
    print("🌐 [RESEARCHER] Running Web Search 1: Viral Script Angles & Hooks...")
    try:
        search_query_ideas = f"{query}"
        web_ideas = web_search.run(search_query_ideas)
    except Exception as e:
        web_ideas = f"Fallback: Creative ideation trends lookup failed. Trace: {e}"

    # Web Search 2: Target product intelligence on the open web based on pre-fed context
    print("🌐 [RESEARCHER] Running Web Search 2: Live Product Intel & Real World Problem Validation...")
    try:
        search_query_product = f"search {PRE_FED_PRODUCT_INFO.strip()}"
        web_product_intel = web_search.run(search_query_product)
    except Exception as e:
        web_product_intel = f"Fallback: Live product lookup skipped or failed. Trace: {e}"

    return {
        "internal_context": internal_context,
        "web_ideas": web_ideas,
        "web_product_intel": web_product_intel,
        "iterations": 0,
        "reviewer_feedback": "First execution loop — no feedback yet."
    }


def director_node(state: AgentState) -> Dict[str, Any]:
    """Step 2: Synthesizes input data and designs the Blueprint (Creative Brief) for the writer."""
    print("\n🎬 [NODE: DIRECTOR] Processing core parameters to draft the Creative Brief...")
    # LOAD FULL DOCUMENTS SO THE DIRECTOR ACTUALLY KNOWS THE PRODUCT
    full_doc_path_1 = "/Users/hpffilms/Desktop/OOLKA_TAKE_3/DATA/PRODUCT/Oolka_Requirement Doc (1).docx.txt" 
    full_doc_path_2 = "/Users/hpffilms/Desktop/OOLKA_TAKE_3/DATA/PRODUCT/Oolka_Requirement Doc (2).docx.txt"
    csv_file_path = "/Users/hpffilms/Desktop/OOLKA_TAKE_3/DATA/PRODUCT/oolkapersonas - oolkapersonas.csv"
    try:
        with open(csv_file_path, mode='r', encoding='utf-8') as file:
            # Read the CSV and convert it into a clean text block
            csv_reader = csv.reader(file)
            csv_data_string = "\n".join([" | ".join(row) for row in csv_reader])
    except FileNotFoundError:
        print(f"⚠️ [DIRECTOR] CSV not found at {csv_file_path}")
        csv_data_string = "No CSV data available."
    try:
        with open(full_doc_path_1, "r", encoding="utf-8") as file:
            full_oolka_doc_1 = file.read()
    except FileNotFoundError:
        full_oolka_doc_1 = state["internal_context"]
        
    try:
        with open(full_doc_path_2, "r", encoding="utf-8") as file:
            full_oolka_doc_2 = file.read()
    except FileNotFoundError:
        full_oolka_doc_2 = state["internal_context"]
    llm = ChatNVIDIA(
        model="nvidia/nemotron-3-super-120b-a12b",
        temperature=0.4, # Lower temperature for structural discipline
        max_completion_tokens=8192,
        reasoning_budget=4096,
        chat_template_kwargs={"enable_thinking": True}
    )

    template = """You are the Master Creative Director for a multi-agent scriptwriting network. Your job is to synthesize raw user requests, internal client documentation, and live web research into an airtight, highly structured Production Blueprint (Creative Brief) for a scriptwriter.

    You do NOT write the final script dialogue. Your job is to define the boundaries, narrative logic, and EXACT product integration.

    ---
    [INPUT DATA SOURCES FOR SYNTHESIS]
    1. User Target Prompt: {user_query}
    2. FULL Oolka Product Manual: {full_oolka_doc_1} \n {full_oolka_doc_2}
    3. Web Trends & Viral Hooks: {web_ideas}
    4. Reviewer QC Feedback: {reviewer_feedback}
    5. FULL CSV Data (Past Hooks/Rules/Metrics): {csv_data_string}
    ---
    [CRITICAL SYNTHESIS RULES]
    1. ZERO HALLUCINATION: You now have the FULL product manual. Read it. Do not invent features.
    2. THE LOGICAL BRIDGE (CRITICAL): You cannot jump from a random everyday problem to a financial app. There MUST be a logical financial pivot. 
       - BAD BRIDGE: Couple argues about buying vegetables -> Friend says "Use Oolka for your CIBIL score!" (Makes no sense).
       - GOOD BRIDGE: Couple argues about not being able to buy a house -> Wife reveals the bank rejected their loan because the husband's CIBIL score is ruined -> Friend says "Use Oolka to fix it."
    3. PACING: Instruct the Writer to keep the final output between 80 and 200 words.


    ---
    [EXPECTED OUTPUT FORMAT: THE PRODUCTION BLUEPRINT]
    Structure your exact output using the following headers:

    # CORE DIRECTIVE & PACING
    - Video Objective: (One sentence defining the goal)
    - Tone & Delivery Style: (e.g., comedic, urgent, relatable Hinglish)

    # CHARACTER CASTING
    (List every character and their personality).

    # NARRATIVE ARCHITECTURE 
    1. THE HOOK: What is the relatable opening action or argument?
    2. Give the most wieghtage to write the complete product desription relavent to the situation
    2. THE FINANCIAL PIVOT (THE BRIDGE): EXACTLY how does this everyday argument reveal a credit/loan/financial problem? You must connect the hook to the product logically here.
    3. THE RESOLUTION (Multi-Feature Walkthrough): You can include up to 3 or 4 Oolka features, but they MUST be introduced as a fluid "walkthrough" or discovery on the phone screen. Instruct the Writer to make the characters interact with the app together. It should feel like one person is quickly showing the other how to solve their problem step-by-step.
    3. THE DISCOVERY (The App Introduction): One character introduces the Oolka app and shows EXACTLY ONE immediate action they can take right now (e.g., checking the report to find the error).
    4. THE TIME JUMP & RESULTS (The Resolution): If the goal is a higher credit score or loan approval, you MUST instruct the Writer to avoid a time-jump (e.g., "A few months later"). Then, show the characters celebrating the final result (e.g., getting the car) using the remaining features like Loan Consolidation.
    ------ THE "SECRET SAUCE": Give the writer one specific copywriting tip (e.g., "Make them interrupt each other during the argument"). """
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm

    # Ensure feedback is defaulted safely if it's the first run
    feedback = state.get("reviewer_feedback", "")
    if not feedback or feedback.strip() == "":
        feedback = "First execution pass. No QC feedback yet."
    
    response = chain.invoke({
        "user_query": state["user_query"],
        "internal_context": state["internal_context"],
        "full_oolka_doc_1": full_oolka_doc_1,
        "full_oolka_doc_2": full_oolka_doc_2,
        "web_ideas": state["web_ideas"],
        "csv_data_string": csv_data_string,
        "web_product_intel": state["web_product_intel"],
        "reviewer_feedback": state["reviewer_feedback"]
    })
    
    return {"director_brief": response.content}


def writer_node(state: AgentState) -> Dict[str, Any]:
    """Step 3: Converts the Director's blueprint into natural script execution."""
    print("\n✍️ [NODE: WRITER] Transcribing production copy and dialogue files...")
    
    llm = ChatNVIDIA(
        model="nvidia/nemotron-3-super-120b-a12b",
        temperature=0.9, # Higher temperature for loose, creative human phrasing
        max_completion_tokens=4096,
        reasoning_budget=1024,
        chat_template_kwargs={"enable_thinking": False}
    )

    template = """You are an elite, high-end commercial scriptwriter. Your entire workflow is strictly governed by the Production Blueprint provided by your Creative Director. 

Your most important job is TONE MIMICRY. You have been provided with internal context containing the client's past successful scripts. You must study the rhythm, conversational slang, hook structure, and sentence lengths of those past scripts and apply that exact style to this new brief.

---
[YOUR INPUT 1: THE DIRECTOR'S BLUEPRINT]
{director_brief}

---
[YOUR INPUT 2: PAST SUCCESSFUL SCRIPTS / STYLE REFERENCE]
{internal_context}

---
[CRITICAL COPYWRITING DIRECTIVES]
1. STYLE CLONING: Read the past scripts in Input 2. Notice how they talk. Do they use short fragments? Do they interrupt each other? Do they use specific Hindi/Hinglish slang? CLONE THAT VIBE EXACTLY.
2. EMBRACE IMPERFECTION: Real humans don't speak in perfect grammar. Use sentence fragments, abrupt starts, natural contractions (it's, gonna, don't), and realistic conversational overlap. 
3. THE HOOK IS KING: The first 5 seconds must sound raw and immediate. No introductions. Drop the viewer right into the middle of the argument or realization.
4. STRICT WORD COUNT: The final spoken dialogue must be strictly between 80 and 200 words. Do not fail this metric.
5. MASTERING HINGLISH: If the script is in Hindi, use Roman Hinglish (e.g., "Bhai kya kar raha hai") OR natural conversational Devanagari mixed with English slang. NEVER combine English and Hindi into fake words (like "स्कोरuparrow" or "क्याsaid"). Speak like a 20-something in a major Indian city.
6. BAN THE PING-PONG: Do not alternate perfectly between characters (A, B, A, B). Use overlapping dialogue, let one character speak a slightly longer frustrated rant, and let the other interrupt them. Use physical actions in brackets like [Groans], [Snatches phone], or [Pacing around] to break up the text.
7. SMOOTH FEATURE STACKING (ANTI-BROCHURE RULE): You must include multiple Oolka features, but you CANNOT list them like a brochure. You must weave them into the action. Have the characters look at the phone screen together and react to the features as a natural, step-by-step fix. 
   - BAD (Robotic List): "Oolka download karo. Yeh Dhruva AI dega, dispute error karega, aur score boost plan dega." 
   - GOOD (The Walkthrough): "Phone de apna. Oolka khol... dekh, Dhruva AI ne tera hidden error pakad liya! Yahi se direct dispute raise kar de, aur yeh jo boost plan hai na, isko follow kar. Mahine bhar mein score wapas upar." 
8. USE CONVERSATIONAL CONNECTORS: When mentioning multiple features, use natural filler words to connect them (e.g., "Aur haan...", "Sath hi sath...", "Dekh yahan pe...").
9. STREET-LEVEL HINGLISH: Stop using literal English-to-Hindi translations. Use natural, everyday urban Indian slang. Use words like: Locha, Panga, Gadbad, Tension mat le, Scene kya hai, Bhai, Yaar, Jugaad, Chindi. 
10. BREATHE BETWEEN FEATURES: If introducing multiple features, let the characters react naturally. Do not fire off 3 features in one long sentence. Break it up with disbelief, relief, or questions.
---
[EXPECTED OUTPUT FORMAT]
You must output ONLY the final script. Format the script cleanly with character names, bracketed visual/audio notes, and the exact spoken dialogue. 

[SCENE START]
**Visual Note:** (Brief setting description)

**Character 1:** (Dialogue)
**Character 2:** (Dialogue)

[SCENE END]


---
[TONE & DIALOGUE CALIBRATION]
Do NOT write robotic, 1-to-1 ping-pong dialogue. People interrupt each other, use slang, and show emotion. 

BAD EXAMPLE (Robotic & Fake):
Rohan: यार, लोन फिर reject हो गया.
Sameer: अरे फिर? क्या हुआ?
Rohan: बैंक बोल रहा है क्रेडिट स्कोर 550.
Sameer: chill kar, Oolka se try karo.

GOOD EXAMPLE (Raw, Natural, High-Retention):
Rohan: (Throws his phone on the bed) Bhai, teesri baar reject hua hai! Dimagh kharab ho gaya hai.
Sameer: Phir se CIBIL ka chakkar? 
Rohan: Aur kya! Keh rahe hain 550 hai. Bhai main toh time pe pay karta hoon!
Sameer: Dekh, tension mat le. Oolka app khol, wahan 24x7 CIBIL expert free mein report nikalega. Pata chal jayega kahan locha hai.
    """
    
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm
    
    response = chain.invoke({"director_brief": state["director_brief"],"internal_context": state["internal_context"]})
    return {"final_script": response.content}


def reviewer_node(state: AgentState) -> Dict[str, Any]:
    """Step 4: Performs automated quality control. Returns strict JSON map."""
    print("\n⚖️ [NODE: REVIEWER] Evaluating final script output against initial guardrails...")
    full_doc_path_1 = "/Users/hpffilms/Desktop/OOLKA_TAKE_3/DATA/PRODUCT/Oolka_Requirement Doc (1).docx.txt" 
    full_doc_path_2 = "/Users/hpffilms/Desktop/OOLKA_TAKE_3/DATA/PRODUCT/Oolka_Requirement Doc (2).docx.txt"
    
    try:
        with open(full_doc_path_1, "r", encoding="utf-8") as file:
            full_oolka_doc_1 = file.read()
    except FileNotFoundError:
        print(f"⚠️ [REVIEWER] Full doc not found at {full_doc_path_1}. Falling back to RAG context.")
        full_oolka_doc_1 = state["internal_context"] # Fallback if file is missing
    try:
        with open(full_doc_path_2, "r", encoding="utf-8") as file:
            full_oolka_doc_2 = file.read()
    except FileNotFoundError:
        print(f"⚠️ [REVIEWER] Full doc not found at {full_doc_path_2}. Falling back to RAG context.")
        full_oolka_doc_2 = state["internal_context"] # Fallback if file is missing
    # Low temperature to ensure accurate evaluations
    llm = ChatNVIDIA(
        model="nvidia/nemotron-3-super-120b-a12b",
        temperature=0.1,
        max_completion_tokens=4096,
        chat_template_kwargs={"enable_thinking": False}
    )

    template = """You are an uncompromising Quality Control (QC) Node in a multi-agent network. Your sole job is to act as a strict regulatory firewall, keeping the Director and Writer models on track when they suffer from "context fatigue" or hallucinate details from the massive RAG data pool. 

You do not write scripts, and you do not edit copy. You audit raw creative scripts against a set of absolute, unalterable guardrails.

---
UNALTERABLE PRODUCTION GUARDRAILS (THE CONTEXT SAFETY BOUNDARIES):

[GUARDRAIL 1: LENGTH & PACING BOUNDARY]
- Metric: The script must fit a strict 50-120 second production window.
- Constraint: The total spoken word count must be between 100 and 250 words. If the script is under 100 words or over 250 words, it is an automatic failure.

[GUARDRAIL 2: PAIN POINT COMPLIANCE]
- Metric: The narrative conflict, scenario, or friction point must directly align with authorized customer problems inside the Oolka Requirement Document.
- Constraint: If the script invents an unauthorized problem, exaggerates a friction point not listed in the data pool, or drifts from the user query's structural intent, it is an automatic failure.

[GUARDRAIL 3: PRODUCT & FEATURE FEASIBILITY]
- Metric: The resolution must feature the Oolka App acting as the solution hero via real, authenticated features.
- Constraint: The script must NEVER invent imaginary app features, UI screens, or actions that do not exist inside the Oolka Requirement Document. If the app is described as doing something it cannot actually do, it is an automatic failure.
    EVALUATION MATRIX:
    - Generated Script Copy: {final_script}
    - Client Constraints & Guidelines: {full_oolka_doc_1}
    - Client Constraints & Guidelines: {full_oolka_doc_2}
---
EVALUATION PROTOCOL:
1. Parse the generated script text and compute an exact word count.
2. Cross-examine the script's setting, characters, and narrative pain points against the Oolka Requirement Document. Look for fabrications.
3. Verify that the resolution uses existing Oolka product capabilities. Flag any imaginary feature drift immediately.

---
CRITICAL COMPLIANCE OUTPUT RULE:
You must output a single, raw, structurally valid JSON object. Do not wrap it in markdown code fences (like ```json) and do not provide introductory text or conversational sign-offs. 

You must explicitly FLAG exactly which points are broken. The output schema must match this layout precisely:

{{
    "metrics": {{
        "total_word_count": <integer>,
        "guardrail_1_passed": <true_or_false>,
        "guardrail_2_passed": <true_or_false>,
        "guardrail_3_passed": <true_or_false>
    }},
    "is_approved": <true_if_all_guardrails_are_true_otherwise_false>,
    "flagged_violations": [
        "If Guardrail 1 failed: [FLAG: GUARDRAIL 1 VIOLATION] - Word count is X words, violating the strict 100-150 word pacing barrier.",
        "If Guardrail 2 failed: [FLAG: GUARDRAIL 2 VIOLATION] - Narrative pain point introduces unauthorized friction points not grounded in the data pool.Relook at the moolak requirement doc for the same.",
        "If Guardrail 3 failed: [FLAG: GUARDRAIL 3 VIOLATION] - Script references a hallucinated Oolka feature ('Example Feature') not found in the product requirement document. Relook at the moolak requirement doc for the same.”
    ],
    "actionable_feedback_for_director": "If approved, write 'Approved'. If false, write a sharp, direct checklist dictating exactly how the Director model must strip away hallucinations, recalculate boundaries, and rewrite the production brief to fulfill the guardrails perfectly."
}}
    EVALUATION MATRIX:
    - Generated Script Copy: {final_script}
    - Client Constraints & Guidelines: {full_oolka_doc_1}
    - Client Constraints & Guidelines: {full_oolka_doc_2}
"""
    
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm
    
    response = chain.invoke({
        "final_script": state["final_script"],
        "full_oolka_doc_1": state["full_oolka_doc_1"],
        "full_oolka_doc_2": state["full_oolka_doc_2"]
    })
    
    # Defensive parsing layer to extract JSON cleanly from raw text
    clean_text = response.content.strip()
    if "```json" in clean_text:
        clean_text = clean_text.split("```json")[1].split("```")[0].strip()
    elif "```" in clean_text:
        clean_text = clean_text.split("```")[1].split("```")[0].strip()

    try:
        data = json.loads(clean_text)
        is_approved = bool(data.get("is_approved", False))
        feedback = str(data.get("feedback", "No readable feedback provided."))
    except Exception:
        print("⚠️ [REVIEWER] Failed parsing direct JSON string block. Defaulting loop execution.")
        is_approved = False
        feedback = "Structural formatting check failed. Ensure the script satisfies all user pacing requirements."

    current_count = state.get("iterations", 0) + 1
    print(f"   -> Loop Iteration: {current_count}/{MAX_RETRY_LOOPS}")
    print(f"   -> Approved Status: {is_approved}")
    print(f"   -> Critic Feedback Note: {feedback}")

    return {
        "is_approved": is_approved,
        "reviewer_feedback": feedback,
        "iterations": current_count
    }


# ==========================================
# 3. ROUTING & LOOP CONTROL PATTERN
# ==========================================
def evaluation_router(state: AgentState) -> str:
    """Evaluates the state metrics to step forward or cycle backward."""
    if state["is_approved"]:
        print("\n🎉 [ROUTER] Script passed all quality criteria successfully.")
        return "end"
    
    if state["iterations"] >= MAX_RETRY_LOOPS:
        print(f"\n🚨 [ROUTER] Loop boundary reached ({MAX_RETRY_LOOPS}/{MAX_RETRY_LOOPS}). Terminating pipeline execution to safeguard tokens.")
        return "end"
    
    print("\n🔁 [ROUTER] Rejection recorded. Routing data back to Director node for revision...")
    return "rewrite"


# ==========================================
# 4. ARCHITECTURAL ASSEMBLY
# ==========================================
def generate_script_from_multi_agent(user_query: str):
    load_dotenv()
    if not os.getenv("NVIDIA_API_KEY"):
        print("❌ Error: NVIDIA_API_KEY environment parameter missing!")
        sys.exit(1)

    # Initialize Graph
    builder = StateGraph(AgentState)

    # Mount Operational Nodes
    builder.add_node("researcher", research_node)
    builder.add_node("director", director_node)
    builder.add_node("writer", writer_node)
    builder.add_node("reviewer", reviewer_node)

    # Map Linear Pathways
    builder.set_entry_point("researcher")
    builder.add_edge("researcher", "director")
    builder.add_edge("director", "writer")
    builder.add_edge("writer", "reviewer")

    # Map Cyclical Conditions
    builder.add_conditional_edges(
        "reviewer",
        evaluation_router,
        {
            "end": END,
            "rewrite": "director"
        }
    )

    # Compile Executable Engine
    compiled_app = builder.compile()

    # Seed Initial State Variables
    initial_payload = {
        "user_query": user_query,
        "internal_context": "",
        "web_ideas": "",
        "web_product_intel": "",
        "director_brief": "",
        "final_script": "",
        "reviewer_feedback": "",
        "iterations": 0,
        "is_approved": False,
        "full_oolka_doc_1": "",
        "full_oolka_doc_2": "",
    }

    print("🤖 Processing Agent Engine Core Execution Loop...")
    final_state = compiled_app.invoke(initial_payload)
    
    return final_state["final_script"]


if __name__ == "__main__":
    print("==================================================")
    print("🎭 Multi-Agent Actor-Critic Scripting Pipeline Engaged")
    print("==================================================\n")
    
    target_prompt = (
        "write a script for an AI/VGI video in which we would show a story of ship and train and they are worried about getting loan rejected and not knowing why thats when we have a oolka app charecter which tell them what to do and gives them advice "
    )
    
    script_output = generate_script_from_multi_agent(target_prompt)
    
    print("\n================= FINAL COMPILED PRODUCTION SCRIPT =================")
    print(script_output)
    print("====================================================================")