# 🤖 AI Agents Explained: What are AI Agents?

---

## 📑 Contents

1. [Limitations of Standard LLMs](#1-limitations-of-standard-llms)
2. [Tools: The Solution](#2-tools-the-solution)
3. [Execution Flow: How an LLM Uses Tools](#3-execution-flow-how-an-llm-uses-tools)
4. [The ReAct Framework](#4-the-react-framework)
5. [Definition: What is an AI Agent?](#5-definition-what-is-an-ai-agent)
6. [Standard LLM vs AI Agent](#6-standard-llm-vs-ai-agent)
7. [Quick Revision](#7-quick-revision)

---

## 1. Limitations of Standard LLMs

A standard LLM does one thing: **takes a prompt → generates text from its pre-trained data.**

**It cannot, on its own:**
- ❌ Perform real-world actions
- ❌ Access databases
- ❌ Call real-time APIs
- ❌ Run a live Google search

### Examples from the lecture

| Request | What the LLM can do | What it cannot do |
|---------|--------------------|-------------------|
| **"Book a flight from Bhopal to Mumbai"** | Explain the *steps* to book a ticket | Actually **book** the ticket |
| **"What is the address of TechSimPlus Learnings?"** | Answer only if that info was in its pre-training data | **Search Google** for information it wasn't trained on |
| **"What is the current temperature in Bhopal?"** | Explain how to check the weather | Call a **live Weather API** for the real-time value |

```mermaid
flowchart LR
    U["User prompt"] --> L["LLM<br/>(pre-trained knowledge only)"]
    L --> T["Text answer"]
    L -. "❌ no access" .-> X["Databases · Live APIs · Google · Real-world actions"]
```

> 🧠 **Key point:** an LLM is a "brain in a jar": it can reason and write, but it has no hands or eyes.

---

## 2. Tools: The Solution

**Tools** = ordinary **programming functions** (in this course, **Python functions**) attached to an LLM so it can interact with external systems.

### Example setup: 3 tools connected to an LLM

| # | Tool | Lets the LLM... |
|---|------|-----------------|
| 1 | **Database Access Tool** | Read and write data (e.g. create a task) |
| 2 | **Weather API Tool** | Fetch live weather |
| 3 | **Google Search Tool** | Search for information it wasn't trained on |

```mermaid
flowchart TD
    LLM(("🧠 LLM"))
    LLM <--> T1["🗄️ Database Access Tool"]
    LLM <--> T2["🌦️ Weather API Tool"]
    LLM <--> T3["🔎 Google Search Tool"]
    T1 <--> D[("Database")]
    T2 <--> W["Weather API"]
    T3 <--> G["Google"]
```

> 💡 The LLM doesn't run the tool by magic. It **decides which tool to use and with what arguments**, and the tool (a function) does the real work.

---

## 3. Execution Flow: How an LLM Uses Tools

### Walkthrough A: "What is the temperature in Bhopal?"

```mermaid
flowchart TD
    A["1. User asks:<br/>'Temperature in Bhopal?'"] --> B["2. LLM checks:<br/>'Can I answer this alone?'"]
    B --> C["3. Realizes it needs<br/>LIVE data"]
    C --> D["4. Selects the<br/>Weather Tool"]
    D --> E["5. Passes arguments<br/>city = 'Bhopal'"]
    E --> F["6. Receives tool response<br/>(e.g. raw weather data)"]
    F --> G{"7. Does this answer<br/>the user's query?"}
    G -->|Yes| H["8. Formats it into<br/>human-readable text"]
    H --> I["✅ 'It is currently X°C in Bhopal.'"]
```

**Step by step**

1. **User asks** for the temperature in Bhopal.
2. LLM **checks** if it can answer on its own.
3. It **realizes** it needs live data it doesn't have.
4. It **selects the Weather Tool**.
5. It **passes the arguments** (the city: Bhopal).
6. It **receives the tool response**.
7. It **verifies** that the response answers the user's query.
8. It **formats** the result into human-readable text.

### Walkthrough B: "Create a task"

```mermaid
flowchart LR
    A["User:<br/>'Create a task'"] --> B["LLM reasons<br/>('brain' picks the right tool)"]
    B --> C["Calls the<br/>DB Access Tool"]
    C --> D["Task is created<br/>in the database"]
    D --> E["✅ Confirmation<br/>returned to the user"]
```

**Step by step**

1. User asks to create a task.
2. The LLM uses its **reasoning ("brain")** to pick the **DB Access Tool**.
3. The tool **executes task creation**.
4. The LLM **returns a confirmation** to the user.

> 🔑 In both walkthroughs the LLM's job is **choosing the right tool and its arguments**. The tool's job is **doing the real-world work**.

---

## 4. The ReAct Framework

- **ReAct = Re**asoning + **Act**ion
- It is a **3-step iterative loop**.

| Step | What happens |
|------|--------------|
| 🧠 **Think** | Decide: answer directly, or take an action? |
| 🛠️ **Action** | Select the right tool and call it with the required arguments |
| 👁️ **Observation** | Inspect the tool's output: does it satisfy the user's request? |

**If the answer is not good enough → loop back** to Think → Action → Observation **until resolved**.

```mermaid
flowchart TD
    S(["User request"]) --> T["🧠 THINK<br/>Answer directly or use a tool?"]
    T -->|"Can answer directly"| F(["✅ Final answer"])
    T -->|"Needs a tool"| A["🛠️ ACTION<br/>Call tool with arguments"]
    A --> O["👁️ OBSERVATION<br/>Inspect the tool output"]
    O --> Q{"Does it satisfy<br/>the request?"}
    Q -->|Yes| F
    Q -->|"No, loop again"| T
```

### The loop applied to "Temperature in Bhopal"

| Loop | Think | Action | Observation |
|------|-------|--------|-------------|
| 1 | "I need live data. Use the Weather Tool." | `weather_tool(city="Bhopal")` | Got the temperature → satisfies the request |
| → | Done | | ✅ Return the formatted answer |

---

## 5. Definition: What is an AI Agent?

### Core formula

```
AI Agent  =  Prompt  +  LLM  +  Tools
```

| Ingredient | Role |
|------------|------|
| **Prompt** | The instructions and the user's request |
| **LLM** | The brain that thinks and decides |
| **Tools** | The hands that act on the outside world |

```mermaid
flowchart LR
    P["📝 Prompt"] --> AG(("🤖 AI Agent"))
    L["🧠 LLM"] --> AG
    T["🛠️ Tools"] --> AG
    AG --> R["Real-world results"]
```

### How are agents built?

- With **native model SDKs** (OpenAI, Google Gemini)
- With **orchestration frameworks**
- ➡️ **This series uses LangChain**, starting with **custom tool creation** in the next lecture.

---

## 6. Standard LLM vs AI Agent

| | **Standard LLM** | **AI Agent** |
|---|------------------|--------------|
| **Core ingredients** | Prompt + LLM | **Prompt + LLM + Tools** |
| **Output** | Text only | Text **and real actions** |
| **Knowledge** | Pre-trained data only | Pre-trained data **+ live data** via tools |
| **External systems** | ❌ No access | ✅ Databases, APIs, Google search |
| **Reasoning style** | Single prompt → response | **ReAct loop** (Think → Action → Observation) |
| **"Temperature in Bhopal?"** | Can't give the live value | Calls the Weather Tool and answers |
| **"Book Bhopal → Mumbai"** | Explains the steps | Can act through a booking tool |
| **"Create a task"** | Describes how | Uses the DB tool and confirms |

---

## 7. Quick Revision

### ✅ 3 Key Takeaways

- **LLMs alone only generate text** from pre-trained data. They can't book tickets, query databases, call live APIs or search Google.
- **Tools** (Python functions) give the LLM external abilities. The **ReAct loop** (**Think → Action → Observation**, repeated until solved) is how it decides when and how to use them.
- **AI Agent = Prompt + LLM + Tools.** In this series we build agents with **LangChain**, starting with custom tools.