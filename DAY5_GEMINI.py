import os
import sys
import json
import csv
import time
import warnings
from typing import TypedDict, Dict, Any
from dotenv import load_dotenv

# Silence harmless warnings
warnings.filterwarnings("ignore")

# LangChain & Google Gemini Endpoints
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

# ==========================================
# CONSTANTS & LOCAL FILE PATHS
# ==========================================
MAX_RETRY_LOOPS = 2

# Local Asset Paths (Ensure these match your exact Mac file locations)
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
    """Step 1: Ingests raw text files natively. NO vector databases or embeddings required!"""
    print("\n🔍 [NODE: RESEARCHER] Ingesting local Oolka documents and running web lookups...")
    query = state["user_query"]
    
    # Read text files directly into memory (Gemini's massive context window handles this easily)
    try:
        with open(DOC_1_PATH, "r", encoding="utf-8") as f: doc_1 = f.read()
    except FileNotFoundError: doc_1 = "Doc 1 missing. Continue without it."
    
    try:
        with open(DOC_2_PATH, "r", encoding="utf-8") as f: doc_2 = f.read()
    except FileNotFoundError: doc_2 = "Doc 2 missing. Continue without it."
    
    try:
        with open(CSV_PATH, mode='r', encoding='utf-8') as f:
            csv_data = "\n".join([" | ".join(row) for row in csv.reader(f)])
    except FileNotFoundError: csv_data = "CSV missing. Continue without it."

    # Web Lookups
    web_search = DuckDuckGoSearchRun()
    print("🌐 [RESEARCHER] Running Web Search 1: Viral Script Angles...")
    try: web_ideas = web_search.run(query)
    except Exception: web_ideas = "Fallback: Trends lookup failed."

    print("🌐 [RESEARCHER] Running Web Search 2: Live Product Intel...")
    try: web_product_intel = web_search.run(f"search {PRE_FED_PRODUCT_INFO.strip()}")
    except Exception: web_product_intel = "Fallback: Product lookup failed."

    return {
        "web_ideas": web_ideas,
        "web_product_intel": web_product_intel,
        "full_oolka_doc_1": doc_1,
        "full_oolka_doc_2": doc_2,
        "csv_data_string": csv_data,
        "iterations": 0,
        "reviewer_feedback": "First execution loop — no feedback yet."
    }

def director_node(state: AgentState) -> Dict[str, Any]:
    """Step 2: The Strategist."""
    time.sleep(5) # API Buffer
    print("\n🎬 [NODE: DIRECTOR] Formulating Oolka Strategy & Core Message Blueprint...")
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-pro",
        temperature=0.3,
        max_output_tokens=2048,
    )

    template = """You are the Creative Director for Oolka. Your job is to set up the Writer for success. 
    You do NOT write the script. You do NOT invent characters, stories, or hooks. 

    Write a strategic blueprint dictating the exact Oolka communication, formatting rules, and product integration constraints.

    ---
    [INPUT DATA FOR SYNTHESIS]
    1. User Target Prompt: {user_query}
    2. Oolka Product Manual: {full_oolka_doc_1} \n {full_oolka_doc_2}
    3. Reviewer QC Feedback (If any): {reviewer_feedback}
    ---
    
    [OUTPUT FORMAT: THE STRATEGIC BRIEF]
    Structure your output EXACTLY like this:

    # 1. CORE OOLKA COMMUNICATION
    (What is the exact, unmissable message we are driving home regarding the user's query?)

    # 2. REQUIRED FORMAT
    (Instruct the Writer to use [VISUAL] and [AUDIO] blocks, keep it to 80-200 words, and mimic natural conversational tone).

    # 3. EXACT APP INTEGRATION POINTS
    (Detail exactly which Oolka features the Writer MUST include. Base this strictly on the Oolka Product Manual).
    """
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm
    
    response = chain.invoke(state)
    return {"director_brief": response.content}

def writer_node(state: AgentState) -> Dict[str, Any]:
    """Step 3: The Executor. Takes the strategy and invents the characters, hook, and story."""
    time.sleep(5) # API Buffer
    print("✍️ [NODE: WRITER] Inventing characters and executing the script...")
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-pro",
        temperature=0.8,
        max_output_tokens=2048,
    )

    template = """You are the Lead Scriptwriter for Oolka. Your Creative Director has given you a strategic blueprint. 

    YOUR CREATIVE RESPONSIBILITIES:
    - INVENT the specific Hook, Characters, Tone, and Story based on the user's topic.
    - Write it natively for Oolka using high-retention, natural human dialogue.
    - Format strictly using [VISUAL] and [AUDIO] tags.
    - Keep the spoken dialogue strictly between 80 and 200 words.

    ---
    [USER TOPIC]: {user_query}
    [DIRECTOR'S STRATEGIC BLUEPRINT]:
    {director_brief}
    [STYLE/TONE PAST SUCCESSES]:
    {csv_data_string}
    ---
    
    CRITICAL COPYWRITING DIRECTIVES:
    1. THE HOOK IS KING: Drop the viewer right into the middle of the argument or realization.
    2. MASTERING HINGLISH: Use everyday urban Indian slang (Locha, Panga, Gadbad).
    3. ANTI-BROCHURE RULE: Weave the required app features into a natural walkthrough. Do not list them like a robot.
    
    Write ONLY the final production script below:
    """
    
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm
    
    response = chain.invoke(state)
    return {"final_script": response.content}

def reviewer_node(state: AgentState) -> Dict[str, Any]:
    """Step 4: The QA Auditor. Verifies word count and app integrations."""
    time.sleep(5) # API Buffer
    print("⚖️ [NODE: REVIEWER] Evaluating final script against guardrails...")
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.0,
        max_output_tokens=1024,
    )

    template = """You are an uncompromising Quality Control (QC) Node. Audit the script against the unalterable guardrails below.

    [GUARDRAIL 1: LENGTH & PACING]
    - The total spoken [AUDIO] word count MUST be between 80 and 200 words. 

    [GUARDRAIL 2: PRODUCT & FEATURE FEASIBILITY]
    - The resolution must feature the Oolka App acting as the solution via real features found in the Product Documents.

    ---
    Generated Script: {final_script}
    Oolka Specs: {full_oolka_doc_1} \n {full_oolka_doc_2}
    ---
    
    You MUST output a single, raw JSON object. Do NOT wrap it in markdown block quotes (e.g., ```json). 

    SCHEMA:
    {{
        "metrics": {{
            "total_word_count": <integer>,
            "guardrail_1_passed": <true_or_false>,
            "guardrail_2_passed": <true_or_false>
        }},
        "is_approved": <true_if_all_guardrails_are_true>,
        "actionable_feedback_for_director": "If approved, write 'APPROVED'. If false, write explicit instructions for the DIRECTOR on how to adjust."
    }}
    """
    
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm
    
    response = chain.invoke(state)
    
    clean_text = response.content.strip()
    if "
http://googleusercontent.com/immersive_entry_chip/0
http://googleusercontent.com/immersive_entry_chip/1
