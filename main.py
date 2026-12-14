import os
import re
import uuid
import whois
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("GROQ_API_KEY environment variable is not set.")

# 1. Domain Availability Tool
@tool
def dc(dom: str) -> str:
    """Check if a .com domain is available using WHOIS."""
    clean_dom = re.sub(r"^https?://", "", dom.strip().lower()).split("/")[0]
    if not clean_dom.endswith(".com"):
        clean_dom = f"{clean_dom}.com"

    try:
        w = whois.whois(clean_dom)
        # python-whois returns a dict with domain_name=None if unregistered
        if w and getattr(w, "domain_name", None):
            return f"{clean_dom}: Domain Not available"
        return f"{clean_dom}: Domain is available"
    except Exception:
        # Most WHOIS lookup errors for .com indicate no match / unregistered
        return f"{clean_dom}: Domain is available"


# 2. LLM & Agent Setup
llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0.8,
    max_tokens=512,
)

SYSTEM_PROMPT = (
    "Role: You are a business website name generator. "
    "Tools: You have the `dc` tool. After brainstorming a domain name, you MUST verify it using `dc`. "
    "Never guess availability. Always append `.com` with no spaces, hyphens, or numbering before calling `dc`. "
    "If `dc` returns 'Domain Not available', discard that name immediately and try a new one. "
    "Stop as soon as you find ONE available `.com` domain. "
    "Output format: Return ONLY the clean available domain name (e.g., acmecloud.com) with zero explanation."
)

memory = InMemorySaver()
name_agent = create_agent(
    model=llm,
    tools=[dc],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=memory,
)

# 3. FastAPI App
app = FastAPI(title="AI Domain Name Generator")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    business_domain: str = Field(..., min_length=2, max_length=100)
    context: str = Field(..., min_length=2, max_length=300)
    thread_id: str | None = None


class FollowUpRequest(BaseModel):
    thread_id: str = Field(..., min_length=5)
    message: str = Field(..., min_length=1, max_length=300)


class AgentResponse(BaseModel):
    thread_id: str
    domain: str


def extract_clean_domain(raw_text: str) -> str:
    # Strip any accidental reasoning tags or extra whitespace
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    match = re.search(r"[a-zA-Z0-9-]+\.com", cleaned, re.IGNORECASE)
    return match.group(0).lower() if match else cleaned


@app.post("/api/generate", response_model=AgentResponse)
def generate_domain(req: GenerateRequest):
    thread_id = req.thread_id or str(uuid.uuid4())
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 20,
    }
    prompt = f"Business Industry/Domain: {req.business_domain}. Preferences/Context: {req.context}"

    try:
        result = name_agent.invoke({"messages": [HumanMessage(content=prompt)]}, config)
        raw_output = result["messages"][-1].content
        return AgentResponse(
            thread_id=thread_id,
            domain=extract_clean_domain(raw_output),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(e)}")


@app.post("/api/followup", response_model=AgentResponse)
def followup_domain(req: FollowUpRequest):
    config = {
        "configurable": {"thread_id": req.thread_id},
        "recursion_limit": 20,
    }

    try:
        result = name_agent.invoke({"messages": [HumanMessage(content=req.message)]}, config)
        raw_output = result["messages"][-1].content
        return AgentResponse(
            thread_id=req.thread_id,
            domain=extract_clean_domain(raw_output),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Follow-up failed: {str(e)}")


# Serve Frontend
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def serve_index():
    return FileResponse("static/index.html")
