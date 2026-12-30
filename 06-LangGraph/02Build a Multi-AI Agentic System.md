# Build a Multi-AI Agentic System from Scratch using LangGraph

**Stack:** Python · LangGraph · LangChain · ChatGroq · Pydantic · Serper API

> ℹ️ The code is taken from your notebook. Two strings that were cut off in the PDF export are marked with comments in Step 6.

---

## 1. TL;DR & LangGraph Workflow

- **Classify, then route:** an LLM labels each question as `coding`, `google_search` or `weather`, and LangGraph sends it to the matching handler.
- **Typed state and typed decisions:** `FlowState` carries data between nodes, and `Literal` with structured output limits the router to valid categories.
- **Use an agent only when you need tools:** coding is a direct LLM call, while search and weather use tool-calling agents.

```mermaid
flowchart TD
    S(["START"]) --> C["Check_question_category<br/>(LLM + Pydantic Structured Output)"]
    C --> R{"route<br/>(Conditional Edge)"}
    R -. "coding" .-> CO["coding<br/>(Direct LLM)"]
    R -. "google_search" .-> G["google_search<br/>(Search Agent)"]
    R -. "weather" .-> W["weather<br/>(Weather Agent)"]
    CO --> E(["END"])
    G --> E
    W --> E

    classDef terminal fill:#1f2937,stroke:#111827,color:#ffffff
    classDef classifier fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef decision fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef specialist fill:#dcfce7,stroke:#16a34a,color:#14532d

    class S,E terminal
    class C classifier
    class R decision
    class CO,G,W specialist
```

**Legend:** solid arrows are fixed edges, dotted arrows are conditional edges. `route` is drawn as a diamond for clarity, but it is **not a node**.

---

## 2. System Architecture & Tech Stack

```mermaid
flowchart LR
    subgraph SCHEMA["State & Schema Layer"]
        FS["FlowState<br/>(Pydantic + Literal)"]
        QC["QuestionCategory<br/>(Pydantic + Literal)"]
    end

    subgraph ORCH["Orchestration Layer"]
        SG["StateGraph"]
        CHK["Check_question_category"]
        RT{"route"}
        SG --> CHK
        CHK --> RT
    end

    subgraph EXEC["Execution & Tools Layer"]
        LLM["Direct ChatGroq<br/>(openai/gpt-oss-120b)"]
        GA["google_agent"]
        SER["GoogleSerperAPIWrapper"]
        WA["weather_agent"]
        GW["@tool get_weather"]
        GA --> SER
        WA --> GW
    end

    FS -. "state schema" .-> SG
    QC -. "output schema" .-> CHK
    RT -. "coding" .-> LLM
    RT -. "google_search" .-> GA
    RT -. "weather" .-> WA
```

| Import | Why it is used |
|---|---|
| `ChatGroq` | LangChain chat model for Groq-hosted LLMs |
| `StateGraph` | Builds a graph whose nodes read and update a shared state |
| `START` | Marks the graph's entry point |
| `END` | Marks where execution stops |
| `BaseModel` | Defines validated schemas (`FlowState`, `QuestionCategory`) |
| `Field` | Adds descriptions that guide the LLM's structured output |
| `Literal` | Restricts a value to a fixed set of strings |
| `create_agent` | Creates a loop where the LLM can call tools and read the results |
| `@tool` | Turns a Python function into an LLM-callable tool |
| `GoogleSerperAPIWrapper` | Fetches Google search results through the Serper API |
| `load_dotenv` | Loads API keys from `.env` |
| `requests` | Calls the OpenWeather API |
| `MemorySaver` | In-memory checkpointer, not used by this graph yet |

---

## 3. Core Concepts Explained Simply

### Shared State
Think of `FlowState` as a **shared form** passed around the team. Each node reads what it needs and writes its result. Your nodes update the state object and return all of it; returning only the changed fields also works.

### Structured Outputs with `Literal`
A plain LLM might reply `"I think this is a weather question!"`, which is useless for routing. `llm.with_structured_output(QuestionCategory)` asks for an object matching the schema, and Pydantic **rejects** any category outside the three allowed values.

> **Valid is not the same as correct.** The schema guarantees an allowed label, not the right one. An invalid label raises an error. The `google_search` default applies only when the field is missing.

### Conditional Edges
A normal edge always goes **A → B**. A conditional edge runs a function on the state and uses its return value to **pick the next node**.

### Custom Tools
A tool is a function plus a **description**. The LLM sees the name, docstring and argument types, then decides whether to call it. The LLM only *requests* the call; the agent runtime *executes* it.

### Agent vs. Direct LLM Call

| | Direct LLM | Agent |
|---|---|---|
| Call | `llm.invoke(prompt)` | `agent.invoke({"messages": [...]})` |
| Read the answer | `response.content` | `response["messages"][-1].content` |
| Tools | None in this design | Search or weather |
| LLM calls | One | Usually two or more when a tool is used |
| Best for | Answering from model knowledge | Fetching external or live data |

---

## 4. How Data Flows Through `FlowState`

```mermaid
sequenceDiagram
    actor U as User
    participant SG as StateGraph
    participant C as Check_question_category
    participant R as route
    participant N as google_search_node
    participant A as google_agent
    participant S as Serper API

    U->>SG: invoke with question "What is the address of TechSimPlus Learnings?"
    Note over SG: question = filled<br/>category = "google_search" (default)<br/>answer = ""
    SG->>C: current state
    C->>C: structured LLM classification
    C-->>SG: update category = "google_search"
    Note over SG: category is now set by the classifier
    SG->>R: evaluate conditional edge
    R-->>SG: "google_search"
    SG->>N: current state
    N->>A: invoke with user message
    A->>S: search query (via tool)
    S-->>A: search results
    A-->>N: messages list, last one is the answer
    N-->>SG: update answer
    Note over SG: answer = filled
    SG-->>U: final state (question, category, answer)
```

`google_search_node` is the Python function; it is registered in the graph under the node name `"google_search"`.

| Step | `question` | `category` | `answer` |
|---|---|---|---|
| Input | populated | `"google_search"` (default) | `""` |
| After classifier | unchanged | `"google_search"` (classified) | `""` |
| After search node | unchanged | unchanged | populated |

---

## 5. Step-by-Step Code Walkthrough

Run the cells in order. This is the code from your notebook.

### Setup

```bash
pip install -U langgraph langchain langchain-groq langchain-community pydantic python-dotenv requests
```

Create a `.env` file:

```text
GROQ_API_KEY=your-groq-key
SERPER_API_KEY=your-serper-key
OPENWEATHER_API_KEY=your-openweather-key
```

### Step 1: Load environment variables

```python
from dotenv import load_dotenv
load_dotenv()
```

### Step 2: Imports

```python
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field
from typing import Literal
from langgraph.checkpoint.memory import MemorySaver

# Libs for Agent
import os
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain.agents import create_agent
from langchain.tools import tool
import requests
```

### Step 3: State and schema

```python
class FlowState(BaseModel):
    question: str = Field(description="User Asked questions")
    category: Literal["google_search", "coding", "weather"] = Field(default="google_search")
    answer: str = Field(default="")


class QuestionCategory(BaseModel):
    category: Literal["google_search", "coding", "weather"] = Field(default="google_search")
```

**Why:** `question` is the only required input. `QuestionCategory` limits the classifier to three labels.

### Step 4: LLM

```python
llm = ChatGroq(model="openai/gpt-oss-120b")
```

### Step 5: Google search agent

```python
search = GoogleSerperAPIWrapper()
memory = MemorySaver()

google_agent = create_agent(
    model=llm,
    tools=[search.run],
    system_prompt="You are a agent and can search for any problem on google"
)
```

**Why:** `search.run` is passed directly as a tool; LangChain builds the tool from the method. `memory` is created but not used yet.

### Step 6: Weather tool and agent

```python
@tool
def get_weather(city: str):
    """
    Get the current weather for a city.

    Use this whenever the user asks about weather, temperature, humidity,
    or conditions for a specific location.

    Args:
        city: Name of the city, e.g. "Mumbai", "London", "New York" etc.

    Returns:
        A formatted string with current temperature (°C), sky condition,
        and humidity for the requested city.

    Raises:
        Returns an error string if the city is not found or the API fails.
    """
    api_key = os.getenv("OPENWEATHER_API_KEY")

    if not api_key:
        return "Error: OPENWEATHER_API_KEY not found in .env file."

    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": city,
        "appid": api_key,
        "units": "metric"
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        data = response.json()

        if response.status_code != 200:
            error_msg = data.get("message", "Unknown error")
            return f"Error fetching weather for {city}: {error_msg}"

        temp = data["main"]["temp"]
        humidity = data["main"]["humidity"]
        condition = data["weather"][0]["description"].capitalize()

        # end of this line was cut off in the PDF
        return f"The current temperture in {city}: {temp}°C, Condition: {condition}, Humidity: {humidity}%"

    except requests.exceptions.RequestException as e:
        return f"Network error while fetching weather for {city}: {str(e)}"


weather_agent = create_agent(
    model=llm,
    tools=[get_weather],
    # end of this prompt was cut off in the PDF
    system_prompt="You are a helpful weather assistant. You have one tool: get_weather."
)
```

### Step 7: Classifier node

```python
def Check_question_category(state: FlowState) -> FlowState:
    st_llm = llm.with_structured_output(QuestionCategory, method="json_schema")
    result = st_llm.invoke(
        f"I want to know the category of my question: {state.question}. "
        "If you are not sure, just give 'google_search' as a category."
    )
    state.category = result.category  # Save the result into state
    return state
```

Test it on its own:

```python
flow = FlowState(question="write the code in python")
Check_question_category(flow)
# FlowState(question='write the code in python', category='coding', answer='')
```

### Step 8: Router

```python
def route(state: FlowState) -> Literal["google_search", "coding", "weather"]:
    return state.category
```

### Step 9: Specialist nodes

```python
def coding_node(state: FlowState) -> FlowState:
    result = llm.invoke(f"You are a coding expert :{state.question}")
    state.answer = result.content
    return state


def weather_node(state: FlowState) -> FlowState:
    result = weather_agent.invoke({"messages": [{"role": "user", "content": state.question}]})
    state.answer = result["messages"][-1].content
    return state


def google_search_node(state: FlowState) -> FlowState:
    result = google_agent.invoke({"messages": [{"role": "user", "content": state.question}]})
    state.answer = result["messages"][-1].content
    return state
```

### Step 10: Build the graph

```python
graph = StateGraph(FlowState)

graph.add_node("Check_question_category", Check_question_category)
graph.add_node("google_search", google_search_node)
graph.add_node("coding", coding_node)
graph.add_node("weather", weather_node)

graph.add_edge(START, "Check_question_category")
graph.add_conditional_edges("Check_question_category", route)
graph.add_edge("coding", END)
graph.add_edge("weather", END)
graph.add_edge("google_search", END)

graph = graph.compile()
```

### Step 11: Visualize

```python
from IPython.display import Image
Image(graph.get_graph().draw_mermaid_png())
```

### Step 12: Invoke

```python
result = graph.invoke({"question": "what is Temperture in pune"})
result
```

```text
{'question': 'what is Temperture in pune',
 'category': 'weather',
 'answer': 'The current temperature in Pune is **27.86 °C**, with **clear skies** and a humidity of **33 %**.'}
```

```python
result = graph.invoke({"question": "what is Temperture in indapur"})
result
```

```text
{'question': 'what is Temperture in indapur',
 'category': 'weather',
 'answer': '28.78 °C, Clear sky, 44 % humidity'}
```

---

## 6. Key LangGraph Rules & Common Gotchas

| Rule | What goes wrong otherwise |
|---|---|
| Strings returned by `route` must **exactly match** names in `add_node()` | `"search"` will not reach the `"google_search"` node |
| Attach `route` with `add_conditional_edges()`, **not** `add_node()` | It returns a node name, not a state update |
| Give every `@tool` function a **docstring** | Tool creation fails without a description, and the LLM relies on it |
| Set `SERPER_API_KEY` **before** creating the wrapper | Initialization fails |
| Set `OPENWEATHER_API_KEY` in `.env` | The weather tool returns an error string |
| Check each `add_node()` name and function pair | Copy-paste errors such as `add_node("weather", coding_node)` run **silently and wrongly** |
| Node names must not match state keys | Do not name a node `answer`, `category` or `question` |
| Use `state.question` inside nodes, `result["answer"]` outside | Mixing them raises attribute or subscript errors |

---

## 7. Production Upgrade (Homework): Real Weather

**Done in your notebook:** `get_weather` in Step 6 calls the OpenWeather API instead of returning a mock value. It reads the key from `.env`, sets a timeout and returns readable error messages.

**Next steps:** handle non-JSON responses, add retries and caching, and test routing on a small labelled set.

---

## 8. Quick-Revision Cheat Sheet

### 5 Takeaways

1. **State** is the contract between nodes.
2. **Nodes** update the state; **edges** control the flow.
3. **Structured output** makes LLM decisions safe to use in code.
4. **Agents** suit tool use; **direct calls** are simpler, cheaper and faster.
5. This is a **router pattern**: one specialist runs per question, and agents do not talk to each other.