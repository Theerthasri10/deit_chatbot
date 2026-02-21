from datetime import datetime, timezone
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from  langchain_core.prompts import ChatPromptTemplate
from pymongo import MongoClient
from fastapi import FastAPI
from starlette.middleware.cors import CORSMiddleware
from pydantic import BaseModel


load_dotenv()
groq_api_key=os.getenv("GROQ_API_KEY")
mongo_uri=os.getenv("MONGODB_URI")
client=MongoClient(mongo_uri)
db=client["chat"]
collection=db["users"]

app=FastAPI() 

class ChatRequest(BaseModel):
    user_id: str
    question: str

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# keep history small to avoid model token limits
HISTORY_MAX_MESSAGES = 12
HISTORY_MAX_CHARS = 1000

prompt = ChatPromptTemplate.from_messages(
    [
        {"role": "system", "content": "You are a diet specialist, providing advice on healthy eating habits and nutrition."},
        {"role": "user", "content": "{history}\nQuestion: {question}"},
    ]
)

llm=ChatGroq(api_key=groq_api_key,model="openai/gpt-oss-20b")
chain=prompt|llm



def get_chat_history(user_id):
    chats = collection.find({"user_id": user_id}).sort("timestamp", 1)
    history = []
    for chat in chats:
        history.append((chat["role"], chat["message"]))
    return history

@app.get("/")
def home():
    return {"message": "Hello, World!Welcome to the diet specialist chatbot API."}

@app.post("/chat")
def chat(request:ChatRequest):
    history=get_chat_history(request.user_id)
    response=chain.invoke({"history": history, "question": request.question})


    
    collection.insert_one({
            "user_id": request.user_id,
            "role": "user",
            "message": request.question,
            "timestamp": datetime.now(timezone.utc)
        })

    collection.insert_one({
            "user_id": request.user_id,
            "role": "assistant",
            "message": response.content,
            "timestamp": datetime.now(timezone.utc)
        })

        # show the assistant reply immediately so the user sees it
    
    return {"response": response.content}
