from langgraph.graph import StateGraph,START,END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt,Command
from state import BlogState
from agent import get_llm,resarch_agent,writer_agent,editor_agent
from typing import Literal

MAX_REVISIONS = 3

#### node->edges

## Defining Nodes

def research_node(state:BlogState) -> str:
    """
    Researcher Agent generates (or revises) the research outline."""
    llm = get_llm()
    resarch_data  = resarch_agent(
        llm = llm,
        topic = state.topic,
        audience = state.audience,
        feedback = state.research_feedback
    )

    state.research = resarch_data
    state.research_feedback = ""
    return state

def human_review_research_node(state: BlogState) -> dict:
    """Pause and ask the human to approve the research or send feedback."""
    decision = interrupt({
            "stage": "research_review",
            "research": state.research,
            "instructions": (
                "Approve to continue to writing, or describe what to change "
                "to send it back to the researcher.")
            })
    
    if isinstance(decision, dict):
        action = decision.get("action","approve")
        feedback = decision.get("feedback","")
    else:
        text = str(decision)

        action = "approve" if text.lower() in ["approve", "approved","ok","yes","process",""] else "revise"
        feedback = "" if action == "approve" else text

    state.research_feedback  = feedback
    return state


def writing_node(state:BlogState) -> str:
    """
    Writer Agent generates full draft blog post.
    """
    llm = get_llm()
    draft_data  = writer_agent(
        llm = llm,
        topic = state.topic,
        audience = state.audience,
        research = state.research,
        feedback = state.draft_feedback
    )

    state.draft = draft_data
    state.draft_feedback = ""
    return state


def human_review_draft_node(state: BlogState) -> dict:
    """Pause and ask the human to approve the draft or send feedback."""
    decision = interrupt({
            "stage": "draft_review",
            "draft": state.draft,
            "instructions": (
                "Approve to continue to editing, or describe what to change "
                "to send it back to the writer.")
            })
    
    if isinstance(decision, dict):
        action = decision.get("action","approve")
        feedback = decision.get("feedback","")
    else:
        text = str(decision)

        action = "approve" if text.lower() in ["approve", "approved","ok","yes","process",""] else "revise"
        feedback = "" if action == "approve" else text

    state.draft_feedback  = feedback
    return state


def editing_node(state:BlogState) -> str:
    """
    Editor Agent edits the blog post.
    """
    llm = get_llm()
    final = editor_agent(
        llm = llm,
        topic = state.topic,
        draft = state.draft,
    )

    state.final_blog = final
    return state

### Conditional Edges

def route_after_research_review(state: BlogState) -> Literal["research_node", "writing_node"]:
    """Route to writing or back to research based on human feedback."""
    if state.research_feedback:
        return "research_node"
    else:
        return "writing_node"


def route_after_draft_review(state: BlogState) -> Literal["writing_node", "editing_node"]:
    """Route to editing or back to writing based on human feedback."""
    if state.draft_feedback and state.revision_count < MAX_REVISIONS:
        return "writing_node"
    else:
        return "editing_node"


### Building the Graph

def build_blog_graph():

    builder = StateGraph(BlogState)

    ### add nodes
    builder.add_node("research_node", research_node)
    builder.add_node("human_review_research_node", human_review_research_node)
    builder.add_node("writing_node", writing_node)
    builder.add_node("human_review_draft_node", human_review_draft_node)
    builder.add_node("editing_node", editing_node)


    ### add edges
    builder.add_edge(START, "research_node")
    builder.add_edge("research_node", "human_review_research_node")
    builder.add_conditional_edges(
    "human_review_research_node",
    route_after_research_review,)
    
    builder.add_edge("writing_node", "human_review_draft_node")
    builder.add_conditional_edges(
    "human_review_draft_node",
    route_after_draft_review,
)


    builder.add_edge("editing_node", END)

    graph = builder.compile(checkpointer=InMemorySaver())
    return graph



