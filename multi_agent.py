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
    temperature=0.6,
    max_completion_tokens=16384,
    reasoning_budget=1024, # Lowered slightly to speed up loops
    chat_template_kwargs={"enable_thinking": True},
)

# The Strict Reviewer (Llama 3.1 - Uses a different server queue to prevent 503 errors)
reviewer_llm = ChatNVIDIA(
    model="meta/llama-3.1-70b-instruct",
    temperature=0.3, # Low temp for strict, analytical grading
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
    
    # Get internal data
    retriever = vector_store.as_retriever(search_kwargs={"k": 15})
    docs = retriever.invoke(state['query'])
    internal_ctx = "\n---\n".join([doc.page_content.strip() for doc in docs]) if docs else "No internal data."
    
    # Get web data
    print("🌐 [AGENT 1: RESEARCHER] Checking live web trends...")
    try:
        web_ctx = DuckDuckGoSearchRun().run(f"relavent content for {state['query']}")
    except:
        web_ctx = "No live trends available."
        
    return {"internal_context": internal_ctx, "web_context": web_ctx, "loop_count": 0}

def writer_node(state: ScriptState):
    """Acts as both the initial writer and the iterative editor based on the loop count."""
    if state["loop_count"] == 0:
        print("✍️ [AGENT 2: WRITER] Drafting the initial script...")
        
        template = """You are an elite scriptwriter FOR OOLKA who specializes in high-retention verbal storytelling. Your core objective is to write incredibly engaging text and dialogues FOR OOLKA. 
        
        Minimize deep focus on visual execution, complex SFX, or BGM. Instead, maximize your focus on the verbal delivery, rhythm, emotional texture of the dialogue, and conversational phrasing. Your constraint is to write a script that takes exactly 50-60 seconds to read aloud. 
        A 60-second script must be between 130 to 150 words TOTAL. Do not exceed this limit.

        ---
        CRITICAL WRITING STYLES & DIALOGUE CONSTRAINTS:
        - EMBRACE HUMAN IMPERFECTIONS: Write exactly how real people talk. Use short, blunt, or uneven sentences. Use colloquial transitions, sentence fragments, and natural contractions (it's, don't, you're, gonna).
        - COHESIVE PACING: Ensure a rhythmic verbal flow. Read the script internally to make sure a speaker can deliver it naturally without running out of breath or sounding like a rigid infomercial.

        ---
        REQUIRED SCRIPT ARCHITECTURE :

        1. [HOOK] (0-5 Seconds)
        - Open with an immediate, counter-intuitive verbal statement or an raw emotional friction point.
        - No introductions, no pleasantries, and no brand mentions. Shock or deeply hook the viewer with the very first line spoken.
        - Keep visual notes minimal; prioritize the raw opening dialogue.

        2. [STORY]
        - The story should be based on the hook and it should be relatable to the viewer.
        - The story should be engaging and it should keep the viewer hooked.

        3. [BRIDGE] (Connecting the story with out product)
        - Seamlessly transition from the narrative to the product introduction in a conversational and engaging manner.
        - Highlight how the product addresses the pain point and delivers value.

        4. [PRODUCT] (The Resolution & Call to Action)
        - Seamlessly bridge the dialogue into the specific solution or feature set without dropping into a generic sales pitch tone.
        - Conclude with a low-friction, high-intent verbal Call to Action (CTA) that sounds like an organic recommendation from a peer.

        ---
        CONTEXTUAL BOUNDARIES:
        
        INTERNAL ASSETS & SOURCE DIRECTIVES:
        {internal_context}

        EXTERNAL LIVE INTERNET TRENDS & VIRAL HOOK DATA:
        {web_context}

        ---
        USER SPECIFIC TASK AND DIRECTIVE:
        {query}

        Synthesize all assets and write the definitive dialogue-driven production script now:
        """
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | writer_llm | StrOutputParser()
        
        draft = chain.invoke(state)
        return {"current_draft": draft}

    else:  
        print("🔧 [AGENT 4: EDITOR] Upgrading story and polishing wordings...")
        
        template = """You are an expert Copy Editor. Your sole task is to upgrade the storytelling creativity and sharpen the dialogue wordings of the draft based on the Director's critique.

        ABS-OLUTE CONSTRAINTS:
        - Do NOT alter the core tone, structure, or product integration architecture. Treat the reference guidelines as fixed boundaries.
        - Focus 100% of your effort on making the dialogue punchier, correcting clunky phrasing, and making the story arc feel more vivid and realistic to the human ear. Lock down the core product rules, but aggressively cut out any conversational fluff to ensure it easily reads in under 60 seconds (130-150 words absolute maximum

        ---
        ORIGINAL REFERENCE DATA (Do not deviate from this tone/product baseline):
        {internal_context}

        ---
        DIRECTOR'S EDITING CRITIQUE:
        {critique}
        
        ---
        PREVIOUS DRAFT:
        {current_draft}
        
        Generate the revised script, maintaining perfect structural alignment with the input data but with optimized story execution and phrasing:
        """ 
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | writer_llm | StrOutputParser()
        
        revised_draft = chain.invoke(state)
        return {"current_draft": revised_draft, "loop_count": state['loop_count'] + 1}


def reviewer_node(state: ScriptState):
    """Critiques the draft. Ensures tone/product rules match input data perfectly."""
    print("\n🧐 [AGENT 3: DIRECTOR] Guarding tone and reviewing story depth...")
    
    template = """You are a meticulous Script Director. Your job is to ensure the draft matches the exact tone, structure, and product specs found in the reference assets, while maximizing how engaging the story is. Your primary job is to ensure the script does not suffer from pacing bloat and stays under the 60-second (150-word) limit.

    CRITICAL EVALUATION CRITERIA:
    1. TONE & PRODUCT CHECK: Does this match the language style, guidelines, and exact product positioning found in the reference data? If the draft drifted away or generalized the product, it must be corrected.
    2. STORY & WORDING CHECK: Is the story idea deeply compelling? Is the dialogue completely natural, or can the wordings be made punchier and more human?
    3. TIMING & LENGTH CHECK: Count the words in the [AUDIO] sections. If the entire script feels longer than 60 seconds (more than 150 words total), you MUST reject it.
    ---
    REFERENCE DATA (The absolute baseline for Tone and Product):
    {internal_context}

    ---
    CURRENT DRAFT:
    {current_draft}

    ---
    OUTPUT INSTRUCTIONS:
    - If the script perfectly hits the required tone, preserves product accuracy, and has an incredible story/wording, reply with exactly one word: APPROVED
    - If it needs work, provide highly specific feedback. Separate your notes into:
      - [KEEP IMMUTABLE]: Point out the tone/product aspects from the reference data that they must NOT change.
      - [IMPROVE STORY & WORDINGS]: Provide creative ideas to elevate the narrative arc, make the character scenario more engaging, or polish the spoken text.
    
    Critique:
    """
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | reviewer_llm | StrOutputParser()
    
    # THIS FIXES IT (Passing both required variables from the LangGraph state):
    critique = chain.invoke({
        "current_draft": state['current_draft'],
        "internal_context": state['internal_context']
    }).strip()
    
    if "APPROVED" in critique.upper():
        print("✅ [AGENT 3: DIRECTOR] The script is APPROVED!")
        return {"critique": "APPROVED"}
    else:
        print(f"⚠️ [AGENT 3: DIRECTOR] Script rejected. Sending to Editor. (Loop {state['loop_count'] + 1})")
        return {"critique": critique}


# ==========================================
# 4. DEFINE THE ROUTER (The Workflow Logic)
# ==========================================
def review_router(state: ScriptState):
    """Decides whether to end the process or loop back to the Editor."""
    # If approved, or if we've already rewritten it 2 times (to prevent infinite loops)
    if state['critique'] == "APPROVED" or state['loop_count'] >= 1:
        if state['loop_count'] >= 3:
            print("\n🛑 [ROUTER] Hard limit reached (2 revision loops completed). Forcing final output.")
        return "end"
    else:
        return "rewrite"

# ==========================================
# 5. BUILD AND COMPILE THE GRAPH
# ==========================================
workflow = StateGraph(ScriptState)

# Add all our Agents to the graph
workflow.add_node("Researcher", data_gatherer_node)
workflow.add_node("Writer", writer_node)
workflow.add_node("Director", reviewer_node)

# Define the linear flow
workflow.set_entry_point("Researcher")
workflow.add_edge("Researcher", "Writer")
workflow.add_edge("Writer", "Director")

# Add the conditional looping logic
workflow.add_conditional_edges(
    "Director",           # Starting from the Director
    review_router,        # Run the routing logic
    {
        "rewrite": "Writer", # If router says 'rewrite', go to Editor
        "end": END           # If router says 'end', finish the program
    }
)

# Connect Editor back to the Director to be reviewed again
workflow.add_edge("Writer", "Director")

# Compile the multi-agent system
multi_agent_system = workflow.compile()

# ==========================================
# 6. EXECUTION BLOCK
# ==========================================
if __name__ == "__main__":
    print("==========================================================")
    print("🎬 Welcome to the Multi-Agent Script Generation Studio!")
    print("==========================================================\n")
    
    user_prompt = "Write a script with a character which is an old man living in an old age home and has the problem of recovery agent people harrasing him for a loan not taken by him."
    
    # Initialize the starting state
    initial_state = {
        "query": user_prompt,
        "internal_context": "",
        "web_context": "",
        "current_draft": "",
        "critique": "",
        "loop_count": 0
    }
    
    # Run the multi-agent graph
    final_state = multi_agent_system.invoke(initial_state)
    
    final_script = final_state["current_draft"]
    
    print("\n================= FINAL APPROVED SCRIPT =================")
    print(final_script)
    print("=========================================================")
    