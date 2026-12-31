<div align="center">

# 🕸️ Introduction to LangGraph

### Multi-agent AI systems explained: nodes, edges, state and graphs

`Python` · `LangGraph` · `Pydantic` · `Multi-Agent AI`

</div>

> 💡 **How to use these notes:** each diagram is followed by a step-by-step explanation. The code in section 4 was run with **LangGraph 1.3** and the outputs shown are real.

---

## 📑 Contents

1. [Introduction: LangChain vs LangGraph](#1-introduction-langchain-vs-langgraph)
2. [Core LangGraph terminology](#2-core-langgraph-terminology)
3. [Real-world workflow use cases](#3-real-world-workflow-use-cases)
4. [Hands-on Python implementation](#4-hands-on-python-implementation)
5. [Common pitfalls & quick revision](#5-common-pitfalls--quick-revision)

---

## 1. Introduction: LangChain vs LangGraph

### 1.1 How LangChain works

LangChain runs a **linear, predefined, single-agent pipeline**:

**User Query → LLM → (optional) Tool Call → Final Response**

The path is decided in advance. The LLM may call a tool, but there is no branching into different workflows, no loops between several agents, and no shared control logic.

### 1.2 Why LangGraph is needed

Real applications often are **not** a straight line:

| Need | Example |
|------|---------|
| **Non-linear workflows** | Different steps depending on what the user asks |
| **Dynamic branching** | "If the order ID is wrong, ask again; if correct, continue" |
| **Loops** | Retry, re-check, or hand control back after a step |
| **Multi-agent systems** | A researcher, a writer and a coder cooperating |
| **Supervisor architecture** | One **supervisor** agent decides which agent works next |

**LangGraph** models the application as a **graph**: nodes do work, edges connect them, and routers choose the path at run time.

### 🧭 Diagram 1: Architecture comparison

```mermaid
flowchart LR
    subgraph LC["LangChain: linear single-agent pipeline"]
        direction LR
        A1["User query"] --> A2["LLM"]
        A2 -->|"tool needed"| A3["Tool call (optional)"]
        A3 --> A4["Final response"]
        A2 -->|"no tool"| A4
    end

    subgraph LG["LangGraph: non-linear graph with a supervisor"]
        direction TB
        B0(["START"]) --> B1{"Supervisor agent<br/>(router)"}
        B1 -->|"research"| B2["Research agent"]
        B1 -->|"write"| B3["Writer agent"]
        B1 -->|"code"| B4["Coder agent"]
        B2 --> B1
        B3 --> B1
        B4 --> B1
        B1 -->|"task complete"| B5(["END"])
    end
```

**Step-by-step explanation**

**LangChain (left)**
1. **User query** enters the pipeline.
2. The **LLM** reads it and decides whether a tool is needed.
3. If yes, the LLM makes a **tool call** (for example a search) and uses the result. If no, it answers directly.
4. The **final response** is returned. The flow always moves forward in one line.

**LangGraph (right)**
1. **START** is the built-in entry point.
2. The **supervisor agent** (a conditional node) reads the request and the current state and **chooses** which specialist runs next.
3. The chosen agent (**research**, **writer** or **coder**) does its unit of work and updates the shared state.
4. Control goes **back to the supervisor**, which looks at the updated state. This is a **loop**, something a linear chain can't express.
5. When the supervisor decides the task is complete, the flow goes to **END**.

> 🔑 **Takeaway:** LangChain = a fixed road. LangGraph = a road network with traffic lights (routers) and the ability to turn back.

### 1.3 Comparison table

| | **LangChain** | **LangGraph** |
|---|---------------|---------------|
| **Execution flow** | Linear, predefined | Graph: any shape you design |
| **Agent support** | Single agent with tools | Single **or multi-agent**, supervisor patterns |
| **Branching and loops** | Limited / not natural | ✅ Conditional edges, loops, cycles |
| **State** | Passed along the chain | Explicit **shared state** all nodes read and update |
| **Best for** | Simple Q&A, RAG, one agent + tools | Complex workflows, multi-agent systems, human-in-the-loop, support bots |

---

## 2. Core LangGraph terminology

| Building block | What it is | Python equivalent |
|----------------|------------|-------------------|
| **Node** | A unit of work | A normal **Python function** that takes the state: `def greet(state): ...` |
| **Conditional node (router)** | Decides **which node runs next** from user intent or state | A **routing function** that returns a node name, plus `add_conditional_edges(...)` |
| **Edge** | A directed connection: "after A, run B" | `graph.add_edge("A", "B")` |
| **START** | Built-in **entry point** of the graph | `from langgraph.graph import START` |
| **END** | Built-in **exit point** | `from langgraph.graph import END` |
| **State (global state)** | One shared data structure passed to and updated by every node | A **Pydantic** class: `class MyState(BaseModel): ...` |

```mermaid
flowchart LR
    S(["START"]) --> N1["Node 1<br/>Python function"]
    N1 --> R{"Conditional node<br/>(router)"}
    R -->|"intent A"| N2["Node 2"]
    R -->|"intent B"| N3["Node 3"]
    N2 --> E(["END"])
    N3 --> E
    ST[("Shared State<br/>Pydantic BaseModel")] -.-> N1
    ST -.-> N2
    ST -.-> N3
```

**Step-by-step explanation**
1. Execution begins at **START** and follows the edge to **Node 1**.
2. Every node receives the **shared state**, does its work and **updates** it (dotted lines).
3. The **router** looks at the state (for example, the detected intent) and picks **Node 2 or Node 3**.
4. Both paths end at **END**.

### Conditional node in code (extra example)

> **Extra Tip:** the lecture introduces the router as a concept. This is the standard LangGraph way to write it, and I ran it.

```python
class S(BaseModel):
    intent: str = ""
    result: str = ""

def router(state: S):
    return state.intent                        # returns the NAME of the next node

def track(state: S):  return {"result": "tracking order"}
def refund(state: S): return {"result": "refund started"}
def other(state: S):  return {"result": "general help"}

g = StateGraph(S)
g.add_node("track", track); g.add_node("refund", refund); g.add_node("other", other)
g.add_conditional_edges(START, router, {"track": "track", "refund": "refund", "other": "other"})
for n in ("track", "refund", "other"):
    g.add_edge(n, END)

app = g.compile()
app.invoke({"intent": "refund"})
```

```text
{'intent': 'refund', 'result': 'refund started'}
```

> 📝 A node can **return a dict of updates** (`{"result": ...}`), and LangGraph merges it into the state.

---

## 3. Real-world workflow use cases

### 🛒 Diagram 2: E-commerce support agent

```mermaid
flowchart TD
    Q(["User question"]) --> R{"Requirements<br/>(conditional node)"}
    R -->|"Track order"| T["Track Order"]
    R -->|"Refund"| RF["Refund"]
    R -->|"Others"| O["General handling"]

    T --> V["Validate Order ID<br/>(shared node)"]
    RF --> V

    V --> VC{"Order ID<br/>correct?"}
    VC -->|"Incorrect"| ASK["Ask for Correct Order ID"]
    ASK --> E1(["END"])

    VC -->|"Correct, came from Track"| F["Fetch Order Details"]
    F --> S["Show Details to User"]
    S --> E2(["END"])

    VC -->|"Correct, came from Refund"| P{"Check Refund Policy:<br/>refund allowed?"}
    P -->|"Allowed"| PR["Process Refund"]
    PR --> E3(["END"])
    P -->|"Not allowed"| REJ["Show Rejection Error"]
    REJ --> E4(["END"])

    O --> E5(["END"])
```

**Step-by-step explanation**

1. **User question** arrives, for example "Where is my order?" or "I want a refund".
2. The **Requirements node** (conditional node) works out the **intent** and routes to one of **three paths**:
   - **Track Order**
   - **Refund**
   - **Others**
3. **Path 1: Track Order.** It goes to **Validate Order ID**.
   - **Incorrect ID** → **Ask for Correct Order ID** → **END**.
   - **Correct ID** → **Fetch Order Details** → **Show Details to User** → **END**.
4. **Path 2: Refund.** It goes to the **same Validate Order ID node**.
   - **Incorrect ID** → **Ask for Correct Order ID** → **END**.
   - **Valid ID** → **Check Refund Policy**:
     - **Allowed** → **Process Refund** → **END**.
     - **Not allowed** → **Show Rejection Error** → **END**.
5. **Path 3: Others.** General handling (small talk, FAQs) → **END**.

**♻️ Node reusability**
- **Track Order** and **Refund** both need a valid order ID, so they **share one `Validate Order ID` node**. It is written **once** and used by two paths.
- After validation, a **conditional edge** reads the state (the original intent) to decide what comes next: `Fetch Order Details` for tracking, or `Check Refund Policy` for refunds. The router only needs to remember the intent in the **shared state**.
- **Conditional routing** appears three times: the Requirements router, the "ID correct?" check, and the "refund allowed?" check.

> 🔑 **Takeaway:** write each capability as a small node once, then wire different paths through it. Fix or improve validation in one place and every path benefits.

---

### 🎬 Diagram 3: Movie ticket booking system

```mermaid
flowchart TD
    U(["User input"]) --> RT{"Requirement Router"}
    RT -->|"Book Ticket"| BK["Book Ticket"]
    RT -->|"Read Booking Status"| ST["Read Booking Status"]
    RT -->|"Cancel Ticket"| CN["Cancel Ticket (request)"]

    BK --> RD["Read / Check Ticket Data<br/>(shared node)"]
    ST --> RD
    CN --> RD

    RD -->|"booking flow"| SEATS["Show Available Seats"]
    SEATS --> CH["User Chooses Seat"]
    CH --> PAY["Payment"]
    PAY --> CONF["Show Confirmation"]
    CONF --> E1(["END"])

    RD -->|"status flow"| SHOW["Show Booking Status"]
    SHOW --> E2(["END"])

    RD -->|"cancel flow"| FND{"Ticket found?"}
    FND -->|"Yes"| DO["Cancel Ticket (update record)"]
    DO --> E3(["END"])
    FND -->|"No"| NF["No Ticket Found"]
    NF --> E4(["END"])
```

**Step-by-step explanation**

1. **User input** goes to the **Requirement Router**, which branches into **Book Ticket**, **Read Booking Status** or **Cancel Ticket**.
2. **Book Ticket**
   - **Read / Check Ticket Data** looks at the ticket data to check **availability**.
   - **Show Available Seats** → **User Chooses Seat** → **Payment** → **Show Confirmation** → **END**.
3. **Read Booking Status**
   - Reads the stored booking data → **Show Booking Status** → **END**.
4. **Cancel Ticket**
   - Reads and checks the ticket → **Ticket Found?**
   - **Yes** → **Cancel Ticket** (update the record) → **END**.
   - **No** → **No Ticket Found** → **END**.

**🧩 Modularity**
- **Read / Check Ticket Data** is a **shared node**: booking, status and cancellation all start by reading ticket data, so it is written once.
- The workflow stays **modular**: add a new feature (for example "Reschedule Ticket") by adding **one branch** that reuses the same read node.
- **User Chooses Seat** and **Payment** are steps where the graph waits for user input. Nothing else changes.

> 🔑 **Takeaway:** complex workflows stay readable when each step is a small node and shared steps are reused instead of copied.

---

## 4. Hands-on Python implementation

### 4.1 Install

```bash
pip install langgraph
```

### 4.2 Imports, state and graph

```python
from pydantic import BaseModel                       # 1. for the state definition
from langgraph.graph import StateGraph, START, END   #    graph builder + entry/exit

# 2. State definition: the shared data every node can read and update
class GreetState(BaseModel):
    message: str = ""                                # default is an empty string

# 3. Graph initialization: tell LangGraph which state to use
graph = StateGraph(GreetState)
```

| Line | Purpose |
|------|---------|
| `BaseModel` | The state is a **Pydantic model**, so its fields are validated and typed |
| `StateGraph` | The graph **builder** |
| `START`, `END` | Built-in **entry** and **exit** points |
| `message: str = ""` | One shared field with a default, so the graph can start with no input |
| `StateGraph(GreetState)` | Creates the graph and attaches the state schema |

### 4.3 Node functions

```python
# 4a. First node: appends to the existing input
def greet(state: GreetState):
    state.message = f"{state.message} - All good"    # APPEND: keeps what came in
    return state

# 4b. Second node: transforms the message
def uppercase(state: GreetState):
    state.message = state.message.upper()
    return state
```

> ### ⚠️ Important concept: overwrite vs append
>
> The node **chooses** how the shared state changes:
>
> | Version | Code | Input `"I love LangGraph"` ends as |
> |---------|------|-------------------------------------|
> | ❌ **Overwrite** | `state.message = "Hello, how are you?"` | `HELLO, HOW ARE YOU?`. The user's input is **lost** |
> | ✅ **Append** | `state.message = f"{state.message} - All good"` | `I LOVE LANGGRAPH - ALL GOOD`. The input is **preserved** |
>
> I ran both. With the overwrite version, the output was `{'message': 'HELLO, HOW ARE YOU?'}`.

### 4.4 Build the graph

```python
# 5. Register nodes (the name must be UNIQUE) and connect them with edges
graph.add_node("greet", greet)
graph.add_node("uppercase", uppercase)

graph.add_edge(START, "greet")          # START -> greet
graph.add_edge("greet", "uppercase")    # greet -> uppercase
graph.add_edge("uppercase", END)        # uppercase -> END
```

- `add_node("name", function)` gives the function a **name inside the graph**.
- `add_edge(from, to)` creates a **directed edge**. Order of the calls doesn't matter, the edges define the flow.
- Adding a second node with an existing name raises:

```text
ValueError: Node `greet` already present.
```

### 4.5 Compile and invoke

```python
# 6. compile() turns the builder into a runnable graph
final_graph = graph.compile()

result = final_graph.invoke({"message": "I love LangGraph"})
print(result)
```

**Output**

```text
{'message': 'I LOVE LANGGRAPH - ALL GOOD'}
```

`invoke` takes the **initial state as a dict** and returns the **final state as a dict**.

To see the state **after each node**, stream the updates:

```python
for step in final_graph.stream({"message": "I love LangGraph"}, stream_mode="updates"):
    print(step)
```

```text
{'greet': {'message': 'I love LangGraph - All good'}}
{'uppercase': {'message': 'I LOVE LANGGRAPH - ALL GOOD'}}
```

| Stage | Where | `message` value |
|-------|-------|-----------------|
| 0 | Input to `START` | `"I love LangGraph"` |
| 1 | After `greet` | `"I love LangGraph - All good"` |
| 2 | After `uppercase` (final) | `"I LOVE LANGGRAPH - ALL GOOD"` |

> Calling `final_graph.invoke({})` with **no message** starts from the default `""` and returns `{'message': ' - ALL GOOD'}`.

### 4.6 Visualize the graph

```python
from IPython.display import Image, display

display(Image(final_graph.get_graph().draw_mermaid_png()))
```

- Works in **Jupyter** and the **VS Code** notebook view.
- ⚠️ By default `draw_mermaid_png()` calls the **mermaid.ink web service**, so it needs an **internet connection**. I couldn't run the image call offline.
- Offline, print the Mermaid **text** and paste it into any Mermaid viewer:

```python
print(final_graph.get_graph().draw_mermaid())
```

```text
graph TD;
	__start__([<p>__start__</p>]):::first
	greet(greet)
	uppercase(uppercase)
	__end__([<p>__end__</p>]):::last
	__start__ --> greet;
	greet --> uppercase;
	uppercase --> __end__;
```

### 🔄 Diagram 4: Code execution and state flow

```mermaid
flowchart LR
    S(["START"]) -->|"input state<br/>message = 'I love LangGraph'"| G["greet node<br/>message = f'{message} - All good'"]
    G -->|"message = 'I love LangGraph - All good'"| U["uppercase node<br/>message = message.upper()"]
    U -->|"message = 'I LOVE LANGGRAPH - ALL GOOD'"| E(["END"])
```

**Step-by-step explanation**

1. `final_graph.invoke({"message": "I love LangGraph"})` creates the **initial state** and enters at **START**.
2. The edge `START → greet` passes the state to **`greet`**. It **appends** `" - All good"`, so `message` becomes `"I love LangGraph - All good"`.
3. The edge `greet → uppercase` passes the **updated** state (the same shared object, now changed) to **`uppercase`**.
4. `uppercase` converts the text, so `message` becomes `"I LOVE LANGGRAPH - ALL GOOD"`.
5. The edge `uppercase → END` finishes the run, and `invoke` returns the **final state** as a dict.

> 🔑 **Takeaway:** the state is **one shared object**. Every node receives what the previous node left behind.

---

## 5. Common pitfalls & quick revision

### ⚠️ Common beginner mistakes

| # | Mistake | What happens | Fix |
|---|---------|--------------|-----|
| 1 | **Duplicate node names** | `ValueError: Node 'greet' already present.` | Every node name must be unique |
| 2 | **Re-running `add_node` in a notebook cell** on the same `graph` object | Same `ValueError` (plus a warning that changes after compile aren't reflected) | Re-create the builder first: `graph = StateGraph(GreetState)`, then add nodes again |
| 3 | **Overwriting state instead of appending** | The user's input silently disappears | Build on the existing value: `f"{state.message} - ..."` |
| 4 | **Calling `invoke` on the builder** | `AttributeError: 'StateGraph' object has no attribute 'invoke'` | Call `graph.compile()` first and invoke the result |
| 5 | **Edge to a node name that doesn't exist** | `ValueError: Found edge ending at unknown node 'nope'` | Use the exact name you passed to `add_node` |

> 📝 **Also remember:** `add_node("greet", greet)` uses a **string name** you choose. `add_edge` refers to that name, not to the function.

### ⏱️ 60-Second Revision Summary

- **LangChain** is a linear, single-agent pipeline (query → LLM → optional tool → answer). **LangGraph** models workflows as a **graph** with branching, loops, multi-agent and supervisor designs.
- **Node** = Python function. **Edge** = directed connection. **Conditional node (router)** = picks the next node from state or intent. **START / END** = built-in entry and exit.
- **State** = one shared **Pydantic `BaseModel`** passed through every node. Nodes **append or overwrite** its fields, so decide deliberately.
- **Build order:** `StateGraph(State)` → `add_node` (unique names) → `add_edge` (`START → ... → END`) → `compile()` → `invoke({...})`.
- **Reuse nodes** (like `Validate Order ID` or `Read Ticket Data`) across paths to keep complex workflows modular. Visualize with `get_graph().draw_mermaid_png()` (needs internet) or `draw_mermaid()`.

<div align="center">

⭐ **Nodes do the work, edges decide the order, state carries the data.**

</div>