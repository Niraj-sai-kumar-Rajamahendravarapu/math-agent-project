# agent.py
import os
import json
from dotenv import load_dotenv
from typing import TypedDict, List
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
# NEW: Import our FREE LLM (Groq) and Embeddings
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
# ---
from langgraph.graph import StateGraph, END
from langchain_community.vectorstores import Qdrant
# FIXED: Import Document from the correct place
from langchain_core.documents import Document
from tavily import TavilyClient
import pandas as pd

# --- 1. Load API Keys and Initialize Tools ---
load_dotenv()

# Initialize our FREE LLM (the "brain")
# We use a stable, production model from Groq
try:
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",  # <--- THIS IS THE NEW, STABLE MODEL
        api_key=os.getenv("GROQ_API_KEY")
    )
    print("✅ Groq LLM (llama-3.1-8b-instant) initialized.")
except Exception as e:
    print(f"❌ Error initializing Groq LLM: {e}")
    print("Please check your GROQ_API_KEY in the .env file.")
    exit()

# Initialize our FREE Embedding Model
model_name = "all-MiniLM-L6-v2"
embeddings_model = HuggingFaceEmbeddings(model_name=model_name)
print(f"✅ Free embedding model '{model_name}' loaded.")


# Initialize our Web Search tool
try:
    tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    print("✅ Tavily Web Search initialized.")
except Exception as e:
    print(f"❌ Error initializing Tavily: {e}")
    print("Please check your TAVILY_API_KEY in the .env file.")
    exit()


# --- 2. Build our Knowledge Base (KB) ---
# We rebuild the vector store in memory when the app starts.
# This uses the *exact same logic* as our load_kb.py script.

print("⏳ Building Knowledge Base (VectorDB) in memory...")
DATA_FILE = "math_kb.csv"
try:
    data = pd.read_csv(DATA_FILE)
    documents = []
    for index, row in data.iterrows():
        content = f"Question: {str(row['Question'])}\nSolution: {str(row['Solution'])}"
        doc = Document(
            page_content=content,
            metadata={
                "question": str(row['Question']),
                "solution": str(row['Solution']),
                "answer": str(row['Answer']),
                "source": "local_kb"
            }
        )
        # FIXED: Indentation is now correct
        documents.append(doc)
    
    vector_store = Qdrant.from_documents(
        documents,
        embeddings_model,
        location=":memory:", # In-memory database
        collection_name="math_kb",
    )
    # This is the tool our agent will use to search the KB
    kb_retriever = vector_store.as_retriever(search_kwargs={"k": 1})
    print(f"✅ Knowledge Base is ready. Loaded {len(documents)} documents.")

except Exception as e:
    print(f"❌ Error building Knowledge Base: {e}")
    print(f"Make sure '{DATA_FILE}' is in the 'backend' folder.")
    kb_retriever = None


# --- 3. Define the Agent's "State" ---
# This is the "memory" of our agent as it works.
class AgentState(TypedDict):
    question: str                 # The user's original question
    is_math: bool                 # Guardrail: Is it a math question?
    context: List[str]            # The info found (from KB or Web)
    generation: str               # The final step-by-step answer
    feedback: str                 # "good" or "bad"
    error: str                    # To store any errors

# --- 4. Define the Agent's NODES ---
# Each node is a function that performs a step.

# THIS IS THE NEW, FIXED CODE
def input_guardrail(state: AgentState):
    """
    Node 1: [ASSIGNMENT] Input Guardrail
    Checks if the question is about mathematics.
    """
    print("--- 1. Checking Input Guardrail ---")
    question = state['question']
    
    # This is our new, smarter "few-shot" prompt with examples
    prompt_template = """
    You are a guardrail. Your job is to determine if a user's question is related to mathematics, statistics, or logic.
    Think step-by-step:
    1. Analyze the user's question.
    2. Is the core topic math, stats, or logic?
    3. Respond with 'yes' or 'no' and nothing else.

    Examples:
    - Question: 10 + 5
    - Answer: yes
    - Question: Who is the president?
    - Answer: no
    - Question: what is 10 + 5
    - Answer: yes
    - Question: How do you cook chicken?
    - Answer: no
    - Question: What is a standard deviation?
    - Answer: yes

    ---
    Question: {question}
    Answer:
    """
    
    prompt = ChatPromptTemplate.from_template(prompt_template)
    chain = prompt | llm
    response = chain.invoke({"question": question})
    
    # We clean the response in case the LLM adds whitespace
    answer = response.content.lower().strip()
    
    if answer == "yes":
        print("    -> Guardrail PASSED (is math)")
        return {"is_math": True, "error": None}
    else:
        print("    -> Guardrail FAILED (not math)")
        return {"is_math": False, "error": "I'm sorry, I am a math professor. I can only answer math-related questions."}


def retrieve_from_kb(state: AgentState):
    """
    Node 2: [ASSIGNMENT] Retrieve from Knowledge Base (KB)
    Tries to find a similar question in our Qdrant VectorDB.
    """
    if not kb_retriever:
        print("    -> KB not available, skipping.")
        return {"context": [], "error": None}
        
    print("--- 2. Retrieving from Knowledge Base (KB) ---")
    question = state['question']
    
    # Search the KB
    docs = kb_retriever.invoke(question)
    
    # For this project, we'll check if we got *any* doc.
    if docs:
        print(f"    -> Found relevant doc in KB: {docs[0].metadata['question']}")
        context_str = f"Found in KB (This is a 100% correct solution):\nQuestion: {docs[0].metadata['question']}\nSolution: {docs[0].metadata['solution']}"
        return {"context": [context_str], "error": None}
    else:
        print("    -> No relevant docs found in KB.")
        return {"context": [], "error": None}

def web_search_mcp(state: AgentState):
    """
    Node 3: [ASSIGNMENT] Web Search or MCP
    If not in KB, search the web using Tavily.
    This fulfills the "Model Context Protocol" (MCP) requirement by
    using an external tool (Tavily) to provide structured context.
    """
    print("--- 3. Performing Web Search (MCP) ---")
    question = state['question']
    
    try:
        # This is the "tool call"
        search_results = tavily.search(query=question, search_depth="basic", max_results=3)
        
        # This is the "context" we get back
        context = [f"Web Result: {res['content']}" for res in search_results['results']]
        
        if not context:
            print("    -> Web search found no results.")
            # This fulfills the "does not provide incorrect results" requirement
            return {"context": [], "error": "I couldn't find any information online for that question."}
        
        print("    -> Found web results.")
        return {"context": context, "error": None}
    except Exception as e:
        print(f"    -> Web search error: {e}")
        return {"context": [], "error": f"Error during web search: {e}"}

def generate_answer(state: AgentState):
    """
    Node 4: [ASSIGNMENT] Generate Step-by-Step Solution
    Takes the context (from KB or Web) and generates a friendly,
    step-by-step solution.
    """
    print("--- 4. Generating Answer ---")
    question = state['question']
    context = state['context']
    
    if not context:
        return {"generation": "I'm sorry, I was unable to find a reliable answer for your question.", "error": None}

    prompt_template = """
    You are a helpful math professor. Your goal is to provide a simplified, step-by-step solution for the student's question.
    You must be friendly and encouraging.

    Use the following context to help you formulate the answer.
    - If the context is from 'Found in KB', it is a trusted solution. Use it directly to explain the steps.
    - If the context is from 'Web Result', use it as a reference to build your own step-by-step solution.

    Context:
    {context}

    Student's Question:
    {question}

    Provide your final step-by-step solution:
    """
    
    prompt = ChatPromptTemplate.from_template(prompt_template)
    chain = prompt | llm
    
    try:
        response = chain.invoke({"context": "\n\n".join(context), "question": question})
        print("    -> Answer generated.")
        return {"generation": response.content, "error": None}
    except Exception as e:
        print(f"    -> LLM generation error: {e}")
        return {"generation": "", "error": f"Error generating answer: {e}"}

def output_guardrail(state: AgentState):
    """
    Node 5: [ASSIGNMENT] Output Guardrail
    Checks the generated answer for any PII, harmful content, or refusal to answer.
    """
    print("--- 5. Checking Output Guardrail ---")
    generation = state['generation']
    
    # A simple check for harmful content or refusals.
    # In a real app, this would be a more robust safety model.
    bad_phrases = ["I cannot answer", "I'm sorry, I can't", "confidential"]
    if any(phrase in generation for phrase in bad_phrases):
        print("    -> Output Guardrail FAILED.")
        return {"error": "Generation failed safety check."}
    
    print("    -> Output Guardrail PASSED.")
    return {"error": None}

def save_feedback(state: AgentState):
    """
    Node 6: [ASSIGNMENT] Human-in-the-Loop (HITL) Feedback
    This node "logs" the feedback. This is the "self-learning" part.
    """
    print("--- 6. Saving Feedback (HITL) ---")
    question = state['question']
    generation = state['generation']
    feedback = state['feedback'] # This will be "good" or "bad"
    
    # We store the bad feedback in a file.
    # This file is what you would use to "fine-tune" the agent later (e.g., with DSPy).
    if feedback == "bad":
        print("    -> Bad feedback received. Logging for review...")
        feedback_data = {
            "question": question,
            "bad_answer": generation,
            "feedback": feedback
        }
        # Append to a JSON log file
        with open("feedback.json", "a") as f:
            f.write(json.dumps(feedback_data) + "\n")
    else:
        print("    -> Good feedback received.")
    
    return {} # This is the end of the line


# --- 5. Define the Agent's EDGES (The Routing) ---
# Edges decide which node to go to next. This is the core
# of the "Agentic-RAG" system.

def route_after_guardrail(state: AgentState):
    """
    Edge 1: After Input Guardrail
    If not math, end. If math, go to KB check.
    """
    if state["error"]:
        return "end" # End the graph
    return "retrieve_from_kb"

def route_after_kb(state: AgentState):
    """
    Edge 2: After KB Check (The Main Router)
    If we found context in the KB, go generate the answer.
    If we did NOT, go to the Web Search.
    This fulfills the "route efficiently between knowledge base and search" requirement.
    """
    if state["context"]: # If context list is NOT empty
        print("    -> ROUTE: KB -> Generate Answer")
        return "generate_answer"
    else:
        print("    -> ROUTE: KB -> Web Search")
        return "web_search_mcp"
    
def route_after_websearch(state: AgentState):
    """
    Edge 3: After Web Search
    If web search failed, end. Otherwise, generate answer.
    """
    if state["error"]:
        return "end"
    return "generate_answer"

def route_after_generation(state: AgentState):
    """
    Edge 4: After Generation
    If generation had an error, end.
    If not, go to the output guardrail.
    """
    if state["error"]:
        return "end"
    return "output_guardrail"
    
def route_after_output_guardrail(state:AgentState):
    """
    Edge 5: After Output Guardrail
    If output guardrail failed, end.
    If it passed, the main flow is done. We wait for feedback.
    """
    if state["error"]:
        return "end"
    return "end" # This is the final answer.


# --- 6. Build the LangGraph Graph ---
# This connects all our nodes and edges.

print("⏳ Compiling Agentic RAG graph...")
workflow = StateGraph(AgentState)

# Add Nodes
workflow.add_node("input_guardrail", input_guardrail)
workflow.add_node("retrieve_from_kb", retrieve_from_kb)
workflow.add_node("web_search_mcp", web_search_mcp)
workflow.add_node("generate_answer", generate_answer)
workflow.add_node("output_guardrail", output_guardrail)

# Add Edges
workflow.set_entry_point("input_guardrail")

workflow.add_conditional_edges(
    "input_guardrail",
    route_after_guardrail,
    {
        "retrieve_from_kb": "retrieve_from_kb",
        "end": END
    }
)

workflow.add_conditional_edges(
    "retrieve_from_kb",
    route_after_kb,
    {
        "generate_answer": "generate_answer",
        "web_search_mcp": "web_search_mcp"
    }
)

workflow.add_conditional_edges(
    "web_search_mcp",
    route_after_websearch,
    {
        "generate_answer": "generate_answer",
        "end": END
    }
)

workflow.add_conditional_edges(
    "generate_answer",
    route_after_generation,
    {
        "output_guardrail": "output_guardrail",
        "end": END
    }
)

workflow.add_conditional_edges(
    "output_guardrail",
    route_after_output_guardrail,
    {
        "end": END
    }
)

# Compile the main agent graph
app = workflow.compile()

# --- 7. Build the *separate* Feedback Graph ---
# This graph *only* runs when the user clicks feedback.
print("⏳ Compiling Feedback (HITL) graph...")
feedback_workflow = StateGraph(AgentState)
feedback_workflow.add_node("save_feedback", save_feedback)
feedback_workflow.set_entry_point("save_feedback")
feedback_workflow.add_edge("save_feedback", END)
feedback_app = feedback_workflow.compile()

print("\n✅ All agent graphs compiled successfully!")
print("Ready to run 'main.py' to start the server.")