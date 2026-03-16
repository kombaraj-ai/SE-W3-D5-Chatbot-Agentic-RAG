# Week 3 -> Day 5 -> Simple Chatbot RAG and Agentic RAG
---

## Table of Contents

1. [Simple Chatbot against a PDF](#simple-chatbot-against-a-pdf)
    *   [Legacy Approach](#legacy-approach)
    *   [Modern Apparoch (LangChain v1+ with LCEL)](#modern-apparoch-langchain-v1-with-lcel)
2. [Agentic RAG](#agentic-rag)
    *   [Agentic RAG: Quick Overview](#agentic-rag-quick-overview)
    *   [Legacy Approach](#legacy-approach---agentic-rag)
    *   [Modern Approach](#modern-approach---agentic-rag)



# Simple Chatbot against a PDF

## Legacy Approach 

```python
import streamlit as st
from PyPDF2 import PdfReader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatOpenAI(api_key=os.getenv("OPENAI_API_KEY"), model_name="gpt-4o", temperature=0.2)

embeddings = OpenAIEmbeddings()

st.title("RAG App: Ask Your PDF Anything")

uploaded_file = st.file_uploader("Upload your PDF document", type=["pdf"])

if uploaded_file is not None:
    raw_text = ""

    try:
        pdf_reader = PdfReader(uploaded_file)
        for page in pdf_reader.pages:
            text = page.extract_text()
            if text:
                raw_text += text

    except Exception as e:
        st.error(f"Error reading PDF: {str(e)}")

    if not raw_text.strip():
        st.error(
            "Could not extract any text from this PDF.\n\n"
            "It may be a scanned image PDF with no selectable text.\n\n"
            "Please use a text-based PDF or run OCR (Optical Character Recognition) first."
        )
    else:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = text_splitter.split_text(raw_text)

        if not chunks:
            st.error("No text chunks found. Nothing to embed.")
        else:
            st.success(f"Loaded! Split into {len(chunks)} chunks.")

            vector_store = FAISS.from_texts(chunks, embedding=embeddings)

            qa = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=vector_store.as_retriever(),
            )

            query = st.text_input("Ask a question about your PDF:")

            if query:
                with st.spinner("Thinking..."):
                    answer = qa.run(query)
                st.subheader("Answer")
                st.write(answer)
```

---

## Modern Apparoch (LangChain v1+ with LCEL)

```python
import streamlit as st
from PyPDF2 import PdfReader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv
import os

load_dotenv()

# Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4o",
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0.2
)

# Initialize embeddings
embeddings = OpenAIEmbeddings()

# RAG prompt template
rag_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant. Use the following context extracted from a PDF
to answer the question. If you don't know the answer from the context, say so clearly.

Context:
{context}

Question: {question}

Answer:"""
)

st.title("RAG App: Ask Your PDF Anything")

uploaded_file = st.file_uploader("Upload your PDF document", type=["pdf"])

if uploaded_file is not None:
    raw_text = ""

    try:
        pdf_reader = PdfReader(uploaded_file)
        for page in pdf_reader.pages:
            text = page.extract_text()
            if text:
                raw_text += text

    except Exception as e:
        st.error(f"Error reading PDF: {str(e)}")

    if not raw_text.strip():
        st.error(
            "Could not extract any text from this PDF.\n\n"
            "It may be a scanned image PDF with no selectable text.\n\n"
            "Please use a text-based PDF or run OCR (Optical Character Recognition) first."
        )
    else:
        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = text_splitter.split_text(raw_text)

        if not chunks:
            st.error("No text chunks found. Nothing to embed.")
        else:
            st.success(f"Loaded! Split into {len(chunks)} chunks.")

            # Build FAISS vector store and retriever
            vector_store = FAISS.from_texts(chunks, embedding=embeddings)
            retriever = vector_store.as_retriever()

            # LCEL RAG chain: retrieve → format → generate → parse
            def format_docs(docs):
                return "\n\n".join(doc.page_content for doc in docs)

            rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | rag_prompt
                | llm
                | StrOutputParser()
            )

            query = st.text_input("Ask a question about your PDF:")

            if query:
                with st.spinner("Thinking..."):
                    answer = rag_chain.invoke(query)
                st.subheader("Answer")
                st.write(answer)
```

---

## What Changed & Why

### 1. Import Paths — Package Restructuring

| Legacy | Modern |
|---|---|
| `from langchain.vectorstores import FAISS` | `from langchain_community.vectorstores import FAISS` |
| `from langchain.text_splitter import RecursiveCharacterTextSplitter` | `from langchain_text_splitters import RecursiveCharacterTextSplitter` |
| `from langchain.chains import RetrievalQA` | *(removed — replaced by LCEL chain)* |
| *(not present)* | `from langchain_core.prompts import PromptTemplate` |
| *(not present)* | `from langchain_core.output_parsers import StrOutputParser` |
| *(not present)* | `from langchain_core.runnables import RunnablePassthrough` |

LangChain v1+ distributes classes across focused packages. Vector stores moved to `langchain_community`, text splitters got their own `langchain_text_splitters` package, and core primitives (prompts, parsers, runnables) live in `langchain_core`. Using the old `langchain.*` paths triggers deprecation warnings.

---

### 2. `model_name` → `model`

```python
# Legacy — deprecated parameter
llm = ChatOpenAI(api_key=os.getenv("OPENAI_API_KEY"), model_name="gpt-4o", temperature=0.2)

# Modern — standardised parameter
llm = ChatOpenAI(
    model="gpt-4o",
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0.2
)
```

`model_name` is the legacy parameter name on `ChatOpenAI`. LangChain v1+ standardises this to `model` across all LLM classes for consistency.

---

### 3. `RetrievalQA` → LCEL RAG Chain

This is the most significant change. `RetrievalQA.from_chain_type()` is a high-level convenience wrapper that is now deprecated. The LCEL equivalent makes every step of the pipeline explicit:

```python
# Legacy — opaque convenience wrapper
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vector_store.as_retriever(),
)
answer = qa.run(query)

# Modern — explicit LCEL pipeline
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)
answer = rag_chain.invoke(query)
```

The LCEL chain has four explicit stages:

- **Retrieve** — `retriever` fetches the top-k relevant documents from FAISS
- **Format** — `format_docs` joins the retrieved `Document` objects into a single context string
- **Generate** — `rag_prompt | llm` fills the prompt template and calls the LLM
- **Parse** — `StrOutputParser()` unwraps the `AIMessage` into a plain string

---

### 4. `RunnablePassthrough` — Passing the Question Through

```python
{"context": retriever | format_docs, "question": RunnablePassthrough()}
```

`RunnablePassthrough()` is a special LCEL primitive that passes its input through unchanged. Here it routes the raw user `query` string directly into the `question` key of the prompt, while the `context` key goes through the retriever pipeline. This is the idiomatic LCEL way to fan a single input into multiple named prompt variables.

---

### 5. Explicit `PromptTemplate` — Replacing the Hidden Default

`RetrievalQA` used a hidden internal prompt. The LCEL version defines `rag_prompt` explicitly as a `PromptTemplate` with `{context}` and `{question}` variables. This makes the prompt visible, editable, and version-controllable — a significant improvement for production RAG systems.

---

### 6. `qa.run()` → `rag_chain.invoke()`

```python
# Legacy
answer = qa.run(query)

# Modern
answer = rag_chain.invoke(query)
```

`.run()` was a shortcut method on `RetrievalQA`. `.invoke()` is the standard LCEL interface, consistent across all runnables. It also unlocks `.stream()` and `.ainvoke()` on the same chain with no extra code.

---

## Bonus: Streaming the Answer in Streamlit

LCEL enables streaming the answer token-by-token with no additional setup:

```python
if query:
    st.subheader("Answer")
    full_answer = ""
    placeholder = st.empty()
    for chunk in rag_chain.stream(query):
        full_answer += chunk
        placeholder.write(full_answer)
```

This is not possible with the legacy `RetrievalQA.run()` pattern.

---

## LCEL RAG Pipeline — Data Flow

```
User Query (string)
       │
       ├──────────────────────────────────┐
       ▼                                  ▼
retriever | format_docs            RunnablePassthrough()
  (FAISS semantic search           (passes query unchanged)
   → join page_content)
       │                                  │
       └──────────┬───────────────────────┘
                  ▼
           rag_prompt (PromptTemplate)
         fills {context} and {question}
                  │
                  ▼
            ChatOpenAI (gpt-4o)
                  │
                  ▼
          StrOutputParser()
         (unwraps AIMessage)
                  │
                  ▼
           Plain string answer
```

---

## Dependencies

```bash
pip install langchain-core langchain-openai langchain-community langchain-text-splitters faiss-cpu streamlit pypdf2 python-dotenv
```

Run the app:

```bash
streamlit run app.py
```

> **Note:** `RetrievalQA`, `langchain.vectorstores`, and `langchain.text_splitter` are all deprecated as of LangChain v0.1. The LCEL RAG chain pattern is the recommended replacement and is the foundation of all modern LangChain RAG applications.


# Agentic RAG

# Agentic RAG: Quick Overview

## What is RAG?

Before understanding Agentic RAG, it helps to understand standard **Retrieval-Augmented Generation (RAG)**.

Standard RAG follows a simple, linear pipeline:

```
User Query → Retrieve Documents → Stuff into Prompt → LLM Generates Answer
```

It works well for straightforward questions against a single, well-structured knowledge base. However, it has hard limitations:

- It retrieves once and answers once — no iteration
- It cannot decide *whether* to retrieve or *what* to retrieve dynamically
- It cannot verify whether the retrieved content was actually useful
- It cannot call external tools, APIs, or search the web
- It fails silently on complex, multi-hop questions

---

## What is Agentic RAG?

**Agentic RAG** upgrades the standard RAG pipeline by wrapping it inside an **autonomous agent loop**. Instead of a fixed retrieve-then-generate sequence, the agent:

1. **Reasons** about what information it needs
2. **Decides** which tool or retrieval strategy to use
3. **Acts** — retrieves, searches, or calls an API
4. **Observes** the result and evaluates its quality
5. **Iterates** — retries, reformulates, or escalates if the result is insufficient
6. **Answers** only when it has sufficient, verified information

The core idea is to give the LLM **agency over the retrieval process** rather than making retrieval a fixed pre-step.

```
                        ┌─────────────────────────────┐
                        │         Agent Loop          │
                        │                             │
  User Query ──────────►│  Reason → Act → Observe     │──────► Final Answer
                        │      ▲           │          │
                        │      └───────────┘          │
                        │    (iterate if needed)      │
                        └─────────────────────────────┘
                                    │
                  ┌─────────────────┼──────────────────┐
                  ▼                 ▼                  ▼
           Vector Store        Web Search          SQL / API
           (PDF chunks)       (SerpAPI etc.)     (structured data)
```

---

## Key Components of Agentic RAG

### 1. The Agent (Reasoning Engine)
The LLM acts as a controller. It reads the query, decides which tool to call, evaluates the result, and decides whether to continue or answer. This is typically implemented using **ReAct** (Reason + Act) or **function calling** patterns.

### 2. Tools
Tools are callable functions the agent can invoke. Common tools in Agentic RAG include:

- **Vector store retriever** — semantic search over embedded documents
- **Web search** — SerpAPI, Tavily, Bing Search
- **SQL query tool** — querying structured databases
- **Document summariser** — for large documents that exceed context limits
- **Calculator / code executor** — for numerical or analytical tasks
- **API caller** — fetching live data from external services

### 3. The Verifier (Self-Reflection)
A key agentic behaviour is **self-evaluation**. After retrieving context, the agent asks itself: *"Is this sufficient to answer the question?"* If not, it retries with a different query, switches tools, or escalates to a fallback. This is the pattern used in the Agentic RAG code from the previous session.

### 4. Memory (Optional)
Agentic RAG systems can maintain **short-term memory** (conversation history within a session) or **long-term memory** (persisted facts across sessions) to improve multi-turn interactions.

---

## Standard RAG vs Agentic RAG

| Feature | Standard RAG | Agentic RAG |
|---|---|---|
| Retrieval strategy | Fixed (always vector search) | Dynamic (chooses best tool) |
| Number of retrieval steps | One | Multiple, iterative |
| Self-evaluation | None | Yes — verifies answer quality |
| Fallback handling | None | Web search, LLM general knowledge |
| Multi-hop reasoning | Poor | Strong |
| Tool usage | No | Yes (search, SQL, APIs, code) |
| Complexity | Low | Medium–High |
| Latency | Low | Higher (more LLM calls) |
| Best for | Simple Q&A on clean docs | Complex, open-ended queries |

---

## Use Cases

### 1. Enterprise Document Intelligence

**Scenario:** A legal team uploads hundreds of contracts and needs to answer complex questions like *"Which contracts expire before Q3 and contain a penalty clause over $50,000?"*

Standard RAG fails here because the answer requires reading multiple documents, extracting structured data, and applying conditional logic. Agentic RAG handles this by:

- Retrieving relevant contract sections from a vector store
- Verifying whether the retrieved text contains the necessary clause details
- Iterating with refined queries if the first retrieval is incomplete
- Synthesising a final answer across multiple retrieved sources

**Tools used:** Vector store retriever, document summariser

---

### 2. Customer Support Automation

**Scenario:** A support bot needs to answer customer questions that may be in the product documentation, the live inventory database, or the order management system.

Agentic RAG routes each query to the right source:

- *"What is your return policy?"* → vector search over documentation
- *"Is the X200 model in stock?"* → SQL query to inventory database
- *"Where is my order #4521?"* → API call to order management system

The agent decides which tool to call based on the nature of the query, rather than always doing a vector search.

**Tools used:** Vector store retriever, SQL tool, REST API caller

---

### 3. Research Assistant

**Scenario:** A researcher asks *"What are the latest findings on GLP-1 receptor agonists for Alzheimer's treatment?"*

The answer may not exist in the internal knowledge base. Agentic RAG:

1. Searches the internal paper library (vector store)
2. Verifies if the retrieved papers are recent and relevant
3. Falls back to a live web search (Tavily or SerpAPI) if internal results are outdated
4. Synthesises findings from both sources into a structured summary

**Tools used:** Vector store retriever, web search, document summariser

---

### 4. Financial Analysis

**Scenario:** An analyst asks *"Compare the revenue growth of our top 5 clients over the last 3 years and flag any that declined."*

This requires structured data retrieval and computation — not document search. Agentic RAG:

1. Queries a SQL database for revenue figures per client per year
2. Uses a code executor tool to compute growth rates
3. Identifies declining clients and retrieves relevant notes from the CRM vector store
4. Combines quantitative results with qualitative context into a final report

**Tools used:** SQL tool, code executor, vector store retriever

---

### 5. Multi-Document Q&A (Multi-Hop Reasoning)

**Scenario:** A user asks *"What did the CEO say about the supply chain issues mentioned in the 2023 annual report?"*

This is a multi-hop question — it requires finding the supply chain section, then finding the CEO's commentary on that specific topic. Standard RAG retrieves a single passage and often misses the connection. Agentic RAG:

1. Retrieves the supply chain section from the annual report
2. Uses that content to formulate a second query targeting the CEO commentary
3. Verifies whether both pieces of context together answer the question
4. Iterates if either piece is missing

**Tools used:** Vector store retriever (multiple passes), verifier

---

### 6. Code Assistant with Documentation Search

**Scenario:** A developer asks *"How do I implement OAuth2 with PKCE in our internal framework? Show me a working example."*

Agentic RAG:

1. Searches internal developer documentation (vector store)
2. If documentation is sparse, falls back to web search for framework-specific examples
3. Executes a code snippet to verify it runs without syntax errors
4. Returns verified, working code with references to the source documentation

**Tools used:** Vector store retriever, web search, code executor

---

### 7. Healthcare Knowledge Base

**Scenario:** A clinician asks *"What is the recommended dosage of metformin for a Type 2 diabetic patient with mild renal impairment?"*

This requires high-confidence answers where hallucination is dangerous. Agentic RAG:

1. Retrieves relevant clinical guidelines from the internal medical knowledge base
2. Runs a strict verifier to confirm the answer is directly supported by the retrieved text
3. If confidence is low, escalates to a flagged response asking the clinician to verify manually
4. Cites the exact source document and section in the response

**Tools used:** Vector store retriever, verifier with confidence scoring, citation extractor

---

## Agentic RAG Patterns

### Pattern 1: Corrective RAG (CRAG)
The agent evaluates the quality of retrieved documents and discards irrelevant ones. If the retrieval quality is low, it triggers a web search fallback before generating an answer.

### Pattern 2: Self-RAG
The agent generates its own retrieval queries, evaluates whether retrieval is even necessary, and critiques its own generated answer before returning it.

### Pattern 3: Adaptive RAG
The agent classifies the query complexity first — simple queries go to standard RAG, complex or ambiguous queries trigger the full agentic loop with multiple tools.

### Pattern 4: Multi-Agent RAG
Different agents specialise in different knowledge domains or tools. An orchestrator agent routes queries to the right specialist agent based on the topic.

---

## Implementation Stack (LangChain v1+ / LCEL)

```python
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.tools import tool
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate

llm = ChatOpenAI(model="gpt-4o", temperature=0)

# Tool 1: Vector store retriever
@tool
def search_documents(query: str) -> str:
    """Search the internal document knowledge base for relevant information."""
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(query)
    return "\n\n".join(doc.page_content for doc in docs)

# Tool 2: Web search fallback
@tool
def web_search(query: str) -> str:
    """Search the web for current information not available in internal documents."""
    # integrate with Tavily or SerpAPI here
    ...

# Agent with tools
tools = [search_documents, web_search]
agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

response = agent_executor.invoke({"input": "Your question here"})
```

---

## When to Use Agentic RAG vs Standard RAG

Use **Standard RAG** when:
- Questions are simple and direct
- A single knowledge base is sufficient
- Latency and cost are top priorities
- The document corpus is clean and well-structured

Use **Agentic RAG** when:
- Questions require multi-hop reasoning across documents
- Multiple data sources need to be combined (docs + database + web)
- Answer quality verification is critical (medical, legal, financial)
- Queries are open-ended and unpredictable in nature
- Fallback behaviour is needed for out-of-scope questions

---

## Summary

Agentic RAG transforms a passive, linear retrieval pipeline into an **active, reasoning system** that can plan, search, verify, and iterate. It brings the flexibility of an autonomous agent to the grounded, factual reliability of retrieval-augmented generation — making it the architecture of choice for production AI applications that need to handle real-world complexity.


## Legacy Approach - Agentic RAG

```python
import os
import streamlit as st
from PyPDF2 import PdfReader
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import faiss
from dotenv import load_dotenv

load_dotenv()

# === API Keys ===
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SERPAPI_KEY = os.getenv("SERPAPI_KEY")

client = OpenAI()

# === Load PDF & create index ===
@st.cache_resource
def load_pdfs_and_create_index(pdf_paths):
    docs = []
    for path in pdf_paths:
        reader = PdfReader(path)
        text = "\n".join(page.extract_text() for page in reader.pages if page.extract_text())
        docs.append(text)

    chunks = []
    for doc in docs:
        for i in range(0, len(doc), 500):
            chunk = doc[i:i+500]
            if chunk.strip():
                chunks.append(chunk)

    model = SentenceTransformer('all-MiniLM-L6-v2')
    vectors = model.encode(chunks)

    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)

    return chunks, index, model

# === Retrieve ===
def retrieve(query, chunks, index, model, top_k=3):
    q_emb = model.encode([query])
    D, I = index.search(q_emb, top_k)
    return [chunks[i] for i in I[0]]

# === Verifier ===
def is_answer_sufficient(query, answer):
    prompt = f"""
Question: {query}
Retrieved Answer: {answer}

Is the retrieved answer sufficient, accurate, and complete? Reply with YES or NO and a short reason.
"""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

# === Fallback: SerpAPI via requests ===
def serp_search(query):
    url = "https://serpapi.com/search.json"
    params = {
        "q": query,
        "api_key": SERPAPI_KEY
    }
    resp = requests.get(url, params=params)
    results = resp.json()
    organic = results.get("organic_results", [])
    snippets = []
    for r in organic:
        snippet = r.get("snippet") or r.get("title")
        if snippet:
            snippets.append(snippet)

    if snippets:
        return "\n".join(snippets)
    else:
        # If search failed, ask LLM to answer from scratch
        fallback_prompt = f"""
The web search for the question "{query}" returned no relevant results.
Please generate a helpful answer to this question using your general knowledge.
"""
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": fallback_prompt}]
        )
        return response.choices[0].message.content

# === Orchestrator ===
def answer_query(query, chunks, index, model):
    retrieved = retrieve(query, chunks, index, model)
    combined = "\n\n".join(retrieved)

    verdict = is_answer_sufficient(query, combined)

    if "YES" in verdict.upper():
        return f"📄 **From PDF:**\n\n{combined}\n\n✅ **Verifier:** {verdict}"
    else:
        serp_result = serp_search(query)
        return f"🔎 **From Web:**\n\n{serp_result}\n\n❌ **Verifier:** {verdict}"

# === Streamlit UI ===
st.title("🤖 Agentic RAG (No Framework)")

uploaded_files = st.file_uploader(
    "Upload your PDFs", type=["pdf"], accept_multiple_files=True
)

if uploaded_files:
    with st.spinner("Processing PDFs..."):
        pdf_paths = []
        for uploaded_file in uploaded_files:
            path = f"./tmp/{uploaded_file.name}"
            with open(path, "wb") as f:
                f.write(uploaded_file.read())
            pdf_paths.append(path)

        chunks, index, model = load_pdfs_and_create_index(pdf_paths)
        st.success("PDFs indexed!")

query = st.text_input("Ask a question:")

if st.button("Get Answer") and query:
    with st.spinner("Answering..."):
        answer = answer_query(query, chunks, index, model)
    st.markdown(answer)
```

---

## Modern Approach - Agentic RAG

```python
import os
import requests
import streamlit as st
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# === API Keys ===
SERPAPI_KEY = os.getenv("SERPAPI_KEY")

# === LLM via LangChain LCEL ===
llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0.3
)

# === Verifier chain ===
verifier_prompt = PromptTemplate(
    input_variables=["query", "answer"],
    template="""
Question: {query}
Retrieved Answer: {answer}

Is the retrieved answer sufficient, accurate, and complete? Reply with YES or NO and a short reason.
"""
)
verifier_chain = verifier_prompt | llm | StrOutputParser()

# === Fallback chain ===
fallback_prompt = PromptTemplate(
    input_variables=["query"],
    template="""
The web search for the question "{query}" returned no relevant results.
Please generate a helpful answer to this question using your general knowledge.
"""
)
fallback_chain = fallback_prompt | llm | StrOutputParser()

# === Load PDF & create index ===
@st.cache_resource
def load_pdfs_and_create_index(pdf_paths):
    docs = []
    for path in pdf_paths:
        reader = PdfReader(path)
        text = "\n".join(page.extract_text() for page in reader.pages if page.extract_text())
        docs.append(text)

    chunks = []
    for doc in docs:
        for i in range(0, len(doc), 500):
            chunk = doc[i:i+500]
            if chunk.strip():
                chunks.append(chunk)

    model = SentenceTransformer('all-MiniLM-L6-v2')
    vectors = model.encode(chunks)

    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)

    return chunks, index, model

# === Retrieve ===
def retrieve(query, chunks, index, model, top_k=3):
    q_emb = model.encode([query])
    D, I = index.search(q_emb, top_k)
    return [chunks[i] for i in I[0]]

# === Verifier ===
def is_answer_sufficient(query, answer):
    return verifier_chain.invoke({"query": query, "answer": answer})

# === Fallback: SerpAPI via requests ===
def serp_search(query):
    url = "https://serpapi.com/search.json"
    params = {"q": query, "api_key": SERPAPI_KEY}
    resp = requests.get(url, params=params)
    results = resp.json()
    organic = results.get("organic_results", [])
    snippets = []
    for r in organic:
        snippet = r.get("snippet") or r.get("title")
        if snippet:
            snippets.append(snippet)

    if snippets:
        return "\n".join(snippets)
    else:
        return fallback_chain.invoke({"query": query})

# === Orchestrator ===
def answer_query(query, chunks, index, model):
    retrieved = retrieve(query, chunks, index, model)
    combined = "\n\n".join(retrieved)

    verdict = is_answer_sufficient(query, combined)

    if "YES" in verdict.upper():
        return f"📄 **From PDF:**\n\n{combined}\n\n✅ **Verifier:** {verdict}"
    else:
        serp_result = serp_search(query)
        return f"🔎 **From Web:**\n\n{serp_result}\n\n❌ **Verifier:** {verdict}"

# === Streamlit UI ===
st.title("🤖 Agentic RAG (No Framework)")

uploaded_files = st.file_uploader(
    "Upload your PDFs", type=["pdf"], accept_multiple_files=True
)

if uploaded_files:
    with st.spinner("Processing PDFs..."):
        pdf_paths = []
        for uploaded_file in uploaded_files:
            path = f"./tmp/{uploaded_file.name}"
            with open(path, "wb") as f:
                f.write(uploaded_file.read())
            pdf_paths.append(path)

        chunks, index, model = load_pdfs_and_create_index(pdf_paths)
        st.success("PDFs indexed!")

query = st.text_input("Ask a question:")

if st.button("Get Answer") and query:
    with st.spinner("Answering..."):
        answer = answer_query(query, chunks, index, model)
    st.markdown(answer)
```

---

## Function Explanations

### `load_pdfs_and_create_index(pdf_paths)`

This function is the **document ingestion and indexing pipeline**. It takes a list of PDF file paths as input and returns three objects: `chunks`, `index`, and `model`.

It first reads each PDF using `PdfReader`, extracts the raw text from every page, and collects all document texts into a list. Each document is then split into overlapping 500-character chunks — a common technique in RAG systems to keep context windows manageable. It then loads `all-MiniLM-L6-v2`, a lightweight sentence embedding model from `SentenceTransformer`, and uses it to convert every chunk into a dense vector. These vectors are stored in a FAISS `IndexFlatL2` index — a flat L2 distance index that performs exact nearest-neighbour search. The `@st.cache_resource` decorator ensures this expensive operation runs only once per session.

---

### `retrieve(query, chunks, index, model, top_k=3)`

This function is the **semantic search layer**. Given a user query, it encodes the query into a vector using the same embedding model, then searches the FAISS index for the `top_k` most semantically similar chunks. It returns the actual text chunks (not their indices) so they can be passed directly to the LLM.

---

### `is_answer_sufficient(query, answer)`

This function is the **self-reflection / verifier step** — the "agentic" part of the system. It takes the original user query and the retrieved PDF context, then asks the LLM to evaluate whether the retrieved answer is sufficient, accurate, and complete, replying with YES or NO plus a short reason.

In the updated LCEL version, this is powered by `verifier_chain.invoke(...)` — a clean LCEL pipe of `verifier_prompt | llm | StrOutputParser()` — instead of a raw `client.chat.completions.create(...)` call. This makes the verifier reusable, testable, and traceable via LangSmith.

---

### `serp_search(query)`

This function is the **web fallback layer**. It is only called when the verifier determines the PDF context is insufficient. It queries SerpAPI's `/search.json` endpoint and extracts snippets from the organic search results. If SerpAPI returns no useful results, it falls back to asking the LLM directly using the `fallback_chain` — another LCEL pipe of `fallback_prompt | llm | StrOutputParser()`.

---

### `answer_query(query, chunks, index, model)`

This is the **orchestrator function** — the top-level controller that ties everything together. It follows a three-step agentic loop:

1. **Retrieve** — calls `retrieve()` to find relevant PDF chunks
2. **Verify** — calls `is_answer_sufficient()` to judge whether the PDF context is good enough
3. **Route** — if YES, returns the PDF answer; if NO, calls `serp_search()` for a web-based answer

This pattern — retrieve → verify → fallback — is the core of an agentic RAG system. The orchestrator makes a dynamic routing decision rather than blindly returning the first retrieved result.

---

### Streamlit UI Block

The UI block handles **file upload and question answering**. It uses `st.file_uploader` with `accept_multiple_files=True` to accept PDFs, saves them to `./tmp/`, then calls `load_pdfs_and_create_index()` to build the search index. Once indexed, the user can type a question into `st.text_input` and click "Get Answer" to trigger the full agentic pipeline via `answer_query()`. The final answer (including the verifier verdict and source label) is rendered as Markdown using `st.markdown()`.

---

## What Changed & Why

### Summary Table

| Area | Legacy | Modern (LCEL) |
|---|---|---|
| LLM client | `from openai import OpenAI` + raw `client.chat.completions.create(...)` | `from langchain_openai import ChatOpenAI` + LCEL chain |
| Verifier call | Raw OpenAI API call inside function | `verifier_chain.invoke(...)` via LCEL |
| Fallback LLM call | Raw OpenAI API call inside `serp_search` | `fallback_chain.invoke(...)` via LCEL |
| Chain composition | N/A (manual API calls) | `prompt \| llm \| StrOutputParser()` |
| Prompt management | f-strings inline in functions | `PromptTemplate` objects, reusable and inspectable |

---

### 1. Raw OpenAI Client → `ChatOpenAI` + LCEL

```python
# Legacy — raw SDK calls scattered across functions
client = OpenAI()
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": prompt}]
)
return response.choices[0].message.content

# Modern — LCEL chain, callable from anywhere
llm = ChatOpenAI(model="gpt-4o", api_key=os.getenv("OPENAI_API_KEY"))
verifier_chain = verifier_prompt | llm | StrOutputParser()
return verifier_chain.invoke({"query": query, "answer": answer})
```

The raw `client.chat.completions.create(...)` pattern is tightly coupled to the OpenAI SDK. Replacing it with LCEL chains means the LLM provider can be swapped (e.g., to Ollama or Anthropic) by changing just the `llm` object — nothing else changes.

---

### 2. Inline f-strings → `PromptTemplate`

Prompts are extracted from inline f-strings inside functions and turned into reusable, named `PromptTemplate` objects (`verifier_prompt`, `fallback_prompt`). This makes prompts easy to inspect, version, and test independently of the function logic.

---

### 3. `StrOutputParser` — Clean String Output

Both chains (`verifier_chain` and `fallback_chain`) end with `StrOutputParser()`, which unwraps the `AIMessage` object that `ChatOpenAI` returns. This means `.invoke()` always returns a plain string — no `.choices[0].message.content` unwrapping needed.

---

## Dependencies

```bash
pip install langchain-core langchain-openai streamlit pypdf2 sentence-transformers faiss-cpu python-dotenv requests
```

Run the app:

```bash
streamlit run app.py
```

> **Note:** The raw `openai` SDK calls (`client.chat.completions.create(...)`) still work but bypass all LangChain tooling — tracing, retries, streaming, and provider swapping. Using LCEL chains wraps these calls in a consistent, observable interface.
