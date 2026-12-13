from typing import Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    request: Dict
    questions: List[str]
    answers: Dict
    search_plan: Dict
    postings: List[Dict]
    retry_count: int
    batch_analyses: List[Dict]
    brief: Dict
