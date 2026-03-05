import os
from typing import TypedDict, List
from langgraph.graph import StateGraph , END
from langchain_groq import ChatGroq
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from urllib.parse import quote_plus
# from dotenv import load_dotenv
# load_dotenv()

llm = ChatGroq(groq_api_key= os.getenv("GROQ_API_KEY") , model_name="llama-3.1-8b-instant",temperature=0.1,max_tokens=1024)

class AgentState(TypedDict):
    question : str
    documents : List[str]
    ans : str
    needs_retrieval : bool


def decide_retrieval(state: AgentState) -> AgentState:
    question = state["question"]
    prompt = f"""
You are an AI controller in a Retrieval-Augmented Generation (RAG) system.

Task:
Decide whether external knowledge retrieval is REQUIRED to answer the user query correctly and confidently.

Rules:
- Choose RETRIEVE if the query:
  - Refers to specific documents, standards, datasets, or user-provided files
  - Requires precise, technical, or domain-specific information
  - Cannot be answered confidently without external sources
- Choose GENERATE if the query:
  - Is conversational or opinion-based
  - Can be answered accurately using general knowledge alone

Important:
- If you are uncertain, choose RETRIEVE.

User Query:
"{question}"

Respond with ONLY one word:
RETRIEVE or GENERATE

"""
    response = llm.invoke(prompt)
    decision = response.content.strip().upper()
    if decision not in {"RETRIEVE","GENERATE"}:
        decision = "RETRIEVE"
    needs_retrieval = decision == "RETRIEVE"
    return {**state, "needs_retrieval": needs_retrieval}

# If needs_retrieval is TRUE:
def retrieve_document(state: AgentState) -> AgentState:
    question = state["question"]
    #Pinecone configuration
    username = quote_plus(os.getenv("MONGO_USERNAME"))
    password = quote_plus(os.getenv("MONGO_PASSWORD"))
    cluster = os.getenv("MONGO_CLUSTER")  # example: cluster0.xxxxx.mongodb.net

# --- Build Proper Mongo URI ---
    mongo_uri = f"mongodb+srv://{username}:{password}@{cluster}/?retryWrites=true&w=majority"

# --- Connect to MongoDB ---
    client = MongoClient(mongo_uri)

# --- Select Database & Collection ---
    db = client["campus_ai"]
    collection = db["academic_vector"]

    model = SentenceTransformer('sentence-transformers/all-MiniLM-L12-v2')
    query_embedding = model.encode(question).tolist()
    pipeline = [
    {
        "$vectorSearch": {
            "index": "academic_index",
            "path": "values",
            "queryVector": query_embedding,
            "numCandidates": 100,
            "limit": 5
        }
    },
    {
            "$project": {
                "_id": 0,
                "id": 1,
                "metadata": 1,
                "score": {"$meta": "vectorSearchScore"}
            }
        }
]

    results = list(collection.aggregate(pipeline))

    context = []

    for doc in results:
        if "metadata" in doc and "text" in doc["metadata"]:
            context.append(doc["metadata"]["text"])

    if not context:
        return {**state, "documents": []}

    return {**state, "documents": context}

def generate_ans(state: AgentState) -> AgentState:
    """
    Generate an answer using the retrieved documents or direct response
    """
    print("STATE KEYS:", state.keys())
    question = state["question"]
    context = state["documents"]

    if context:
        prompt = f"""Based on the following context, answer the question:

Context:
{context}

Question: {question}

Answer:"""
    else:
        prompt = f"Answer the following question: {question}"
    
    response = llm.invoke(prompt)
    answer = response.content
    return {**state, "ans": answer}

def should_retrieve(state: AgentState)-> str:
    if state["needs_retrieval"]:
        return "retrieve"   
    else:
        return "generate"

workflow = StateGraph(AgentState)

workflow.add_node("decide",decide_retrieval)
workflow.add_node("retrieve",retrieve_document)
workflow.add_node("generate",generate_ans)

workflow.set_entry_point("decide")

workflow.add_conditional_edges(
    "decide",
    should_retrieve,
    {
        "retrieve": "retrieve",
        "generate": "generate"
    }
)

workflow.add_edge("retrieve","generate")
workflow.add_edge("generate",END)

app = workflow.compile()


def ask_question(state: AgentState):
    return app.invoke(state)