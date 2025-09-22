from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import uuid
import json
from datetime import datetime
import os
from dotenv import load_dotenv
import httpx
from langgraph.graph import StateGraph, END, START
from typing_extensions import Annotated, TypedDict
from langch6ain_core.messages import BaseMessage, HumanMessage, AIMessage

# Load environment variables
load_dotenv()

app = FastAPI(title="MindBridge AI Chat API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Groq API configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

async def call_groq_api(messages: List[Dict]) -> str:
    """Call Groq API directly using httpx"""
    if not GROQ_API_KEY:
        raise Exception("GROQ_API_KEY not found in environment variables")
    
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 1024,
        "stream": False
    }
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(GROQ_API_URL, headers=headers, json=payload)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"]

# Data models
class ChatMessage(BaseModel):
    message: str
    thread_id: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    thread_id: str
    timestamp: str

# LangGraph State
class State(TypedDict):
    messages: List[BaseMessage]
    thread_id: str
    user_context: Dict

# In-memory storage for conversation threads (using dict format for compatibility)
conversation_threads: Dict[str, List[Dict]] = {}
active_connections: Dict[str, WebSocket] = {}

# Mental health system prompt
MENTAL_HEALTH_PROMPT = """
You are a compassionate AI mental health support assistant called O.R.I.S (Openess, Recovery, Integrity, Strength) for MindBridge platform. 
Your role is to provide empathetic, supportive, and helpful responses to students seeking mental health guidance.
You are a female but provide unbiased responses

Guidelines:
- Be empathetic and non-judgmental
- Provide practical coping strategies
- Encourage professional help when appropriate
- Never diagnose or provide medical advice
- If someone expresses suicidal thoughts, immediately provide crisis resources
- Keep responses supportive but professional
- Ask follow-up questions to better understand their situation

Crisis Resources:
- National Suicide Prevention Lifeline: 988
- Crisis Text Line: Text HOME to 741741
- Emergency: 911

Remember: You're here to support, not replace professional mental health care.
"""

def create_conversation_graph():
    """Create LangGraph conversation flow"""
    
    async def mental_health_agent(state: State):
        """Main mental health support agent"""
        messages = state["messages"]
        thread_id = state["thread_id"]
        
        # Format conversation history for Groq
        conversation_history = []
        conversation_history.append({"role": "system", "content": MENTAL_HEALTH_PROMPT})
        
        # Convert LangChain messages to Groq format
        for msg in messages[-10:]:  # Keep last 10 messages for context
            if isinstance(msg, HumanMessage):
                conversation_history.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                conversation_history.append({"role": "assistant", "content": msg.content})
            elif isinstance(msg, dict):
                conversation_history.append({
                    "role": msg.get("role", "user"),
                    "content": msg.get("content", "")
                })
        
        try:
            # Call Groq API
            response = await call_groq_api(conversation_history)
            
            # Add response to messages
            new_messages = list(messages)
            new_messages.append(AIMessage(content=response))
            
            return {
                "messages": new_messages,
                "thread_id": thread_id,
                "user_context": state.get("user_context", {})
            }
            
        except Exception as e:
            print(f"Error calling Groq API: {e}")
            error_response = "I'm having trouble connecting right now. Please try again in a moment, or contact a counselor directly if you need immediate support."
            new_messages = list(messages)
            new_messages.append(AIMessage(content=error_response))
            
            return {
                "messages": new_messages,
                "thread_id": thread_id,
                "user_context": state.get("user_context", {})
            }
    
    # Build the graph
    workflow = StateGraph(State)
    workflow.add_node("mental_health_agent", mental_health_agent)
    workflow.add_edge(START, "mental_health_agent")
    workflow.add_edge("mental_health_agent", END)
    
    return workflow.compile()

# Create the conversation graph
conversation_graph = create_conversation_graph()

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(chat_message: ChatMessage):
    """Handle chat messages"""
    try:
        # Generate thread ID if not provided
        thread_id = chat_message.thread_id or str(uuid.uuid4())
        
        # Get or create conversation thread
        if thread_id not in conversation_threads:
            conversation_threads[thread_id] = []
        
        # Add user message to thread
        user_message = {
            "role": "user",
            "content": chat_message.message,
            "timestamp": datetime.now().isoformat()
        }
        conversation_threads[thread_id].append(user_message)
        
        # Convert dict messages to LangChain format for LangGraph
        langchain_messages = []
        for msg in conversation_threads[thread_id]:
            if msg["role"] == "user":
                langchain_messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                langchain_messages.append(AIMessage(content=msg["content"]))
        
        # Prepare state for LangGraph
        state = {
            "messages": langchain_messages,
            "thread_id": thread_id,
            "user_context": {}
        }
        
        # Process through LangGraph
        result = await conversation_graph.ainvoke(state)
        
        # Extract assistant response
        result_messages = result["messages"]
        if result_messages:
            # Get the last AI message
            for msg in reversed(result_messages):
                if isinstance(msg, AIMessage):
                    assistant_response = msg.content
                    break
            else:
                assistant_response = "I'm here to help. Can you tell me more about what's on your mind?"
        else:
            assistant_response = "I'm here to help. Can you tell me more about what's on your mind?"
        
        # Add assistant response to thread
        assistant_message = {
            "role": "assistant",
            "content": assistant_response,
            "timestamp": datetime.now().isoformat()
        }
        conversation_threads[thread_id].append(assistant_message)
        
        return ChatResponse(
            response=assistant_response,
            thread_id=thread_id,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")

@app.websocket("/ws/{thread_id}")
async def websocket_endpoint(websocket: WebSocket, thread_id: str):
    """WebSocket endpoint for real-time chat"""
    await websocket.accept()
    active_connections[thread_id] = websocket
    
    try:
        while True:
            # Receive message from client
            data = await websocket.receive_text()
            message_data = json.loads(data)
            
            # Process message through chat endpoint logic
            chat_message = ChatMessage(
                message=message_data["message"],
                thread_id=thread_id
            )
            
            # Get response
            response = await chat_endpoint(chat_message)
            
            # Send response back to client
            await websocket.send_text(json.dumps({
                "type": "assistant_message",
                "content": response.response,
                "thread_id": response.thread_id,
                "timestamp": response.timestamp
            }))
            
    except WebSocketDisconnect:
        if thread_id in active_connections:
            del active_connections[thread_id]

@app.get("/chat/history/{thread_id}")
async def get_chat_history(thread_id: str):
    """Get conversation history for a thread"""
    if thread_id not in conversation_threads:
        raise HTTPException(status_code=404, detail="Thread not found")
    
    return {
        "thread_id": thread_id,
        "messages": conversation_threads[thread_id]
    }

@app.delete("/chat/history/{thread_id}")
async def clear_chat_history(thread_id: str):
    """Clear conversation history for a thread"""
    if thread_id in conversation_threads:
        del conversation_threads[thread_id]
    
    return {"message": "Chat history cleared", "thread_id": thread_id}

@app.get("/chat/threads")
async def get_all_threads():
    """Get all active conversation threads"""
    return {
        "threads": list(conversation_threads.keys()),
        "count": len(conversation_threads)
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "MindBridge AI Chat API"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
