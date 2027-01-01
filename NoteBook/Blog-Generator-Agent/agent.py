import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

### GET LLM
def get_llm(model_name :str = "openai/gpt-oss-120b",temperature:float = 0.5):
    api_key  = os.getenv("GROQ_API_KEY")

    llm = ChatGroq(model = model_name,temperature=temperature,api_key=api_key)
    return llm





### Research Agent

RESEARCHER_PROMPT = ChatPromptTemplate.from_messages([
    {"role":"system","content":"""

    You are a Researcher Agent. Given a blog topic and target audience, produce a clear, 
    structured research outline that includes:
    - 5 to 7 key points the blog should cover
    - Important facts, stats, and examples for each point
    - A suggested angle or hook

    Be concise. Use bullet points. Do not write the full blog yet.

"""},
{"role":"user","content":"Topic:{topic},Audience :{audience},{revision_hints},Write the research outline now."}
])


def resarch_agent(llm:ChatGroq,topic:str,audience:str,feedback:str = "") -> str:
    revision_hints = f"The human provided this feedback on your previous research - please address it : {feedback}"

    if not feedback:
        revision_hints = "This is your first attempt."

    chain = RESEARCHER_PROMPT | llm

    result  = chain.invoke({
        "topic":topic,
        "audience":audience,
        "revision_hints":revision_hints
        
    })

    return result.content





## writer agent

WRITER_PROMPT = ChatPromptTemplate.from_messages([
    {"role":"system","content":"""

   You are a Blog Writer Agent. Using the research notes provided, write a complete, engaging blog post.

Rules:
- Length: 500 to 800 words
- Structure: catchy title, intro hook, 3 to 5 main sections with H2 headings, and a conclusion
- Tone: clear, friendly, and suited for the target audience
- Use Markdown formatting
- Do not add a word count line at the end

"""},
    {"role":"user","content":"""
    Topic: {topic},
    Audience: {audience},
    Research Notes: {research},

    {revision_hints}

    Write the full blog post now."""
     }])


## Writer Agent Function
def writer_agent(llm:ChatGroq,topic:str,audience:str,research:str = "",feedback:str = "") -> str:
    revision_hints = f"The human provided this feedback on your previous draft and asked for these changes: {feedback} please apply this chaange during writing a blog."



    if not feedback:
        revision_hints = "This is your first attempt."

    chain = WRITER_PROMPT | llm
    print(revision_hints)

    result  = chain.invoke({
        "topic":topic,
        "audience":audience,
        "research":research,
        "revision_hints":revision_hints
    })

    return result.content





## Editor Agent

EDITOR_PROMPT = ChatPromptTemplate.from_messages([
           {"role": "system",
            "content": """You are an Editor Agent, the final quality gate before publishing.
                          Take the draft and produce the final publishable version. Specifically:
                          - Fix grammar, spelling, phrasing, and awkward sentences
                          - Improve flow and transitions between sections
                          - Make the title and intro more compelling if needed
                          - Keep the same structure and Markdown formatting
                          - Output only the final published blog post, no commentary
                          - Blog wording should look human-written, not AI-generated, and avoid special characters and complex or fancy words.
            """},

        { "role": "user",
          "content": """Topic: {topic},
                        Draft: {draft}
                        Return the published blog post.""",}
                        
])


def editor_agent(llm:ChatGroq,topic:str,draft:str) -> str:
    chain = EDITOR_PROMPT | llm

    result  = chain.invoke({
        "topic":topic,
        "draft":draft
    })

    return result.content


