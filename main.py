# main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
# Import our two compiled agents from agent.py
from agent import app as math_agent_app
from agent import feedback_app as math_feedback_app

# Initialize FastAPI app
app = FastAPI(title="Math Professor Agent")

# --- CORS Middleware ---
# This is CRITICAL. It allows our React frontend (on port 3000)
# to talk to this backend (on port 8000).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"], # The address of our React app
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Pydantic Models (Data Validation) ---
# Defines the expected JSON for a question
class QueryRequest(BaseModel):
    question: str

# Defines the JSON we will send back as an answer
class QueryResponse(BaseModel):
    answer: str
    error: str | None

# Defines the expected JSON for feedback
class FeedbackRequest(BaseModel):
    question: str
    generation: str
    feedback: str # "good" or "bad"

# --- API Endpoints ---

@app.get("/")
def read_root():
    return {"message": "Math Agent API is running."}


@app.post("/ask", response_model=QueryResponse)
def ask_agent(request: QueryRequest):
    """
    This is the main endpoint to ask a question.
    It runs the main LangGraph agent.
    """
    print(f"\n--- New Query Received ---")
    print(f"Question: {request.question}")
    
    # Run the main agent graph
    inputs = {"question": request.question}
    try:
        final_state = math_agent_app.invoke(inputs)
        
        if final_state.get("error"):
            print(f"Error processed: {final_state['error']}")
            return QueryResponse(answer="", error=final_state["error"])
        
        answer = final_state.get("generation", "No generation found.")
        print(f"Sending answer: {answer[:100]}...") # Log first 100 chars
        return QueryResponse(answer=answer, error=None)
        
    except Exception as e:
        print(f"--- AGENT INVOCATION ERROR --- \n{e}")
        return QueryResponse(answer="", error=str(e))


@app.post("/feedback")
def log_feedback(request: FeedbackRequest):
    """
    This is the HITL feedback endpoint.
    It runs the separate feedback graph.
    """
    print(f"\n--- Feedback Received ---")
    print(f"Feedback: {request.feedback}")
    
    # Run the *separate* feedback graph
    inputs = {
        "question": request.question,
        "generation": request.generation,
        "feedback": request.feedback
    }
    try:
        math_feedback_app.invoke(inputs)
        print("Feedback logged successfully.")
        return {"status": "feedback logged"}
    except Exception as e:
        print(f"--- FEEDBACK ERROR --- \n{e}")
        return {"status": "error logging feedback"}


# --- Run the Server ---
if __name__ == "__main__":
    print("Starting FastAPI server at http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)