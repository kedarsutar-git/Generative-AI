from pydantic import BaseModel

class BlogState(BaseModel):
    # user Input
    topic: str = ""
    audience : str = "general readers "

    # Researcher Output
    research :  str = ""
    research_feedback : str = ""

    # writer Output
    draft : str = ""
    draft_feedback : str = ""

    # Editer Output
    final_blog : str = ""

    # Metadata
    revision_count : int = 0




