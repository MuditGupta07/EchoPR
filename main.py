import os
import hmac
import hashlib
import json
import logging
import time
import requests
from typing import List
from datetime import datetime
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request, BackgroundTasks, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import aiosqlite
from github import Github, Auth
import google.generativeai as genai

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("echo-pr")

# Load environment variables
load_dotenv()

DATABASE_NAME = "memory.db"

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initializing SQLite database on startup...")
    async with aiosqlite.connect(DATABASE_NAME) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS user_mistakes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                github_username TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                category TEXT,
                mistake_summary TEXT NOT NULL
            )
        """)
        await db.commit()
    logger.info("Database table 'user_mistakes' is verified/created.")
    yield

app = FastAPI(
    title="EchoPR Review Engine",
    description="Secure FastAPI-based GitHub App analyzing PRs against historical developer mistakes.",
    version="1.0.0",
    lifespan=lifespan
)

# Helper functions for database operations
async def fetch_previous_mistakes(github_username: str) -> List[str]:
    async with aiosqlite.connect(DATABASE_NAME) as db:
        async with db.execute(
            "SELECT mistake_summary FROM user_mistakes WHERE github_username = ?", 
            (github_username,)
        ) as cursor:
            rows = await cursor.fetchall()
            return [row[0] for row in rows]

async def insert_new_mistake(github_username: str, category: str, mistake_summary: str):
    async with aiosqlite.connect(DATABASE_NAME) as db:
        await db.execute(
            "INSERT INTO user_mistakes (github_username, category, mistake_summary) VALUES (?, ?, ?)",
            (github_username, category, mistake_summary)
        )
        await db.commit()

# FLATTENED Pydantic Schemas for Gemini Structured Response (Fixes allOf bug)
class PRReviewItem(BaseModel):
    file_path: str = Field(description="The relative path to the file containing the issue.")
    line_number: int = Field(description="The 1-based line number where the issue occurs in the file.")
    severity: str = Field(description="The severity level of the issue. MUST be exactly 'info', 'warning', or 'critical'.")
    comment: str = Field(description="The review comment pointing out the issue. Explicitly point out repeated past mistakes.")
    new_mistake_summary: str = Field(description="A concise summary of any new mistake. Leave as an empty string '' if it is not a new mistake.")

class PRReviewResponse(BaseModel):
    reviews: List[PRReviewItem] = Field(description="A list of individual PR review comments.")

# Helper to authenticate with GitHub App Integration
def get_github_client(installation_id: int) -> Github:
    app_id = int(os.environ["GITHUB_APP_ID"])
    private_key_path = os.environ["GITHUB_PRIVATE_KEY_PATH"]
        
    with open(private_key_path, "r", encoding="utf-8") as f:
        private_key = f.read()
        
    auth = Auth.AppAuth(app_id, private_key).get_installation_auth(installation_id)
    return Github(auth=auth)

# Asynchronous pull request processing logic
async def process_pull_request(payload: dict):
    try:
        logger.info("Starting PR review background processing...")
        pr_number = payload["pull_request"]["number"]
        repo_name = payload["repository"]["full_name"]
        github_username = payload["pull_request"]["user"]["login"]
        
        previous_mistakes = await fetch_previous_mistakes(github_username)
        
        installation_id = payload["installation"]["id"]
        g = get_github_client(installation_id)
        repo = g.get_repo(repo_name)
        pr = repo.get_pull(pr_number)
        files = pr.get_files()
            
        diff_text = "".join([f"File: {f.filename}\nPatch:\n{f.patch}\n\n" for f in files if f.patch])
        if not diff_text:
            return
            
        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        history_str = "\n".join(f"- {m}" for m in previous_mistakes) if previous_mistakes else "None recorded."
        
        prompt = f"Review the following Pull Request diff for the user '{github_username}'.\n\n### User's Previous Mistakes History:\n{history_str}\n\n### Pull Request Diff:\n{diff_text}"
        
        system_instruction = "You are a senior principal engineer reviewing code. Analyze the diff. If the user repeats a mistake found in their past history, you MUST explicitly point it out in your comment."
        
        model = genai.GenerativeModel("gemini-2.5-flash", system_instruction=system_instruction)
        
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                response_schema=PRReviewResponse
            )
        )
        
        review_response = PRReviewResponse.model_validate_json(response.text)
        commits = list(pr.get_commits())
        latest_commit = commits[-1]
            
        for item in review_response.reviews:
            try:
                pr.create_review_comment(body=item.comment, commit=latest_commit, path=item.file_path, line=item.line_number)
            except Exception as e:
                logger.warning(f"Could not post review on {item.file_path}:{item.line_number}. Error: {e}")
                
            if item.new_mistake_summary:
                await insert_new_mistake(github_username, item.severity, item.new_mistake_summary)
                    
        logger.info("PR review background processing completed successfully.")
        
    except Exception as e:
        logger.exception(f"Unexpected error in process_pull_request: {e}")

# Background task to process conversational replies
async def process_conversation(payload: dict):
    try:
        pr_number = payload["pull_request"]["number"]
        repo_name = payload["repository"]["full_name"]
        installation_id = payload["installation"]["id"]
        g = get_github_client(installation_id)
        repo = g.get_repo(repo_name)
        pr = repo.get_pull(pr_number)
        
        bot_username = "echopr"
        comment_payload = payload["comment"]
        commenter = comment_payload["user"]["login"]
        
        if commenter == bot_username or commenter.endswith("[bot]"):
            return
            
        comment_id = comment_payload["id"]
        thread_root_id = comment_payload.get("in_reply_to_id") or comment_id
        
        comments_in_thread = [c for c in pr.get_review_comments() if c.id == thread_root_id or c.in_reply_to_id == thread_root_id]
        comments_in_thread.sort(key=lambda x: x.created_at)
        history_text = "\n".join([f"{c.user.login}: {c.body}" for c in comments_in_thread])
        
        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        system_instruction = "You are a pragmatic senior engineer. A developer replied to your code review. If their pushback is valid, concede gracefully. If not, explain why the fix is still needed. Be concise."
        model = genai.GenerativeModel("gemini-2.5-flash", system_instruction=system_instruction)
        
        prompt = f"Below is a code review conversation thread on GitHub.\n\n### Discussion Thread:\n{history_text}\n\nReply to the last developer comment in the thread."
        response = model.generate_content(prompt)
        reply_body = response.text.strip()
        
        if reply_body:
            pr.create_review_comment(body=reply_body, commit=repo.get_commit(comment_payload["commit_id"]), path=comment_payload["path"], in_reply_to=thread_root_id)
            
    except Exception as e:
        logger.exception(f"Unexpected error in process_conversation: {e}")

# Background task to process auto-fixes triggered by /fix comment command
async def process_auto_fix(payload: dict):
    try:
        pr_number = payload["issue"]["number"]
        repo_name = payload["repository"]["full_name"]
        installation_id = payload["installation"]["id"]
        g = get_github_client(installation_id)
        repo = g.get_repo(repo_name)
        pr = repo.get_pull(pr_number)
        bot_username = "echopr"
        
        unresolved_comments = []
        for c in pr.get_review_comments():
            author = c.user.login
            if author == bot_username or author.endswith("[bot]"):
                unresolved_comments.append({"body": c.body, "path": c.path, "line": c.line})
                
        if not unresolved_comments:
            return
            
        diff_text = "".join([f"File: {f.filename}\nPatch:\n{f.patch}\n\n" for f in pr.get_files() if f.patch])
        if not diff_text:
            return
            
        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        system_instruction = "You are a pragmatic senior engineer. Apply the suggested fixes to the source code. Return ONLY the raw, patched source code for the files that need fixing. Do not write markdown backticks, comments, or explanations outside the requested format."
        model = genai.GenerativeModel("gemini-2.5-flash", system_instruction=system_instruction)
        
        comments_str = "".join([f"{i}. File: {uc['path']}, Line: {uc['line']}, Feedback: {uc['body']}\n" for i, uc in enumerate(unresolved_comments, 1)])
        prompt = f"Apply the suggested review fixes to the files in the following Pull Request.\n\n### Unresolved Review Comments:\n{comments_str}\n\n### Pull Request Diff:\n{diff_text}\n\nFormat your output by putting the filename on its own line prefixed with '=== FILE: <filename> ===', followed by the raw patched code of that file. Do not include markdown backticks or extra explanations."
        
        response = model.generate_content(prompt)
        lines = response.text.splitlines()
        patched_files, current_file, current_content = {}, None, []
        
        for line in lines:
            if line.startswith("=== FILE: ") or line.startswith("// FILE: ") or line.startswith("# FILE: "):
                if current_file and current_content:
                    patched_files[current_file] = "\n".join(current_content)
                current_file = line.split("FILE: ")[1].replace("===", "").strip()
                current_content = []
            else:
                if not current_file and unresolved_comments:
                    current_file = unresolved_comments[0]["path"]
                current_content.append(line)
                    
        if current_file and current_content:
            patched_files[current_file] = "\n".join(current_content)
            
        if not patched_files:
            return
            
        branch_name = f"echopr-autofix-{pr_number}-{int(time.time())}"
        repo.create_git_ref(ref=f"refs/heads/{branch_name}", sha=pr.head.sha)
        
        for file_path, patched_content in patched_files.items():
            try:
                current_sha = repo.get_contents(file_path, ref=branch_name).sha
                repo.update_file(path=file_path, message=f"EchoPR Auto-Fix: Address review feedback in {file_path}", content=patched_content, sha=current_sha, branch=branch_name)
            except Exception:
                repo.create_file(path=file_path, message=f"EchoPR Auto-Fix: Create and address review feedback in {file_path}", content=patched_content, branch=branch_name)
                
        repo.create_pull(
            title=f"EchoPR Auto-Fixes for PR #{pr_number}",
            body=f"This automated Pull Request contains fixes suggested by EchoPR to address unresolved review comments in PR #{pr_number}.",
            base=pr.head.ref,
            head=branch_name
        )
        
    except Exception as e:
        logger.exception(f"Unexpected error in process_auto_fix: {e}")

# Webhook endpoint
@app.post("/webhook")
async def webhook(request: Request, background_tasks: BackgroundTasks):
    webhook_secret = os.environ.get("GITHUB_WEBHOOK_SECRET")
    signature_header = request.headers.get("X-Hub-Signature-256")
    if not signature_header or not signature_header.startswith("sha256="):
        raise HTTPException(status_code=401, detail="Unauthorized")
        
    body_bytes = await request.body()
    computed_signature = hmac.new(webhook_secret.encode("utf-8"), body_bytes, hashlib.sha256).hexdigest()
    
    if not hmac.compare_digest(computed_signature, signature_header[7:]):
        raise HTTPException(status_code=401, detail="Unauthorized")
        
    payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
    event_type = request.headers.get("X-GitHub-Event")
    logger.info(f"Webhook signature verified. Received event: '{event_type}'")
    
    if event_type == "pull_request" and payload.get("action") in ("opened", "synchronize"):
        pr_user = payload.get("pull_request", {}).get("user", {}).get("login", "")
        if not pr_user.endswith("[bot]"):
            background_tasks.add_task(process_pull_request, payload)
    elif event_type == "pull_request_review_comment" and payload.get("action") == "created":
        if not payload.get("comment", {}).get("user", {}).get("login", "").endswith("[bot]"):
            background_tasks.add_task(process_conversation, payload)
    elif event_type == "issue_comment" and payload.get("action") == "created" and "pull_request" in payload.get("issue", {}):
        if "/fix" in payload.get("comment", {}).get("body", ""):
            background_tasks.add_task(process_auto_fix, payload)
            
    return JSONResponse(status_code=202, content={"status": "Accepted"})

@app.get("/")
async def root():
    return {"message": "EchoPR Review Engine is active and listening for webhooks."}