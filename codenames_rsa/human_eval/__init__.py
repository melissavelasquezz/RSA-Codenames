"""Human-evaluation study (proposal 3.3): schedules, game sessions, logging, analysis.

The Streamlit front end is in `human_eval/app.py`; everything in here is UI-independent.
"""

from .analysis import BlockRecord, blocks_from_events, summarize_by_condition
from .schedule import HUMAN, Block, Participant, Schedule, assign_blocks, make_schedule
from .session import RATING_SCALE, HumanGame, Phase
from .study_log import StudyLogger, load_events

__all__ = [
    "HUMAN",
    "RATING_SCALE",
    "Block",
    "BlockRecord",
    "HumanGame",
    "Participant",
    "Phase",
    "Schedule",
    "StudyLogger",
    "assign_blocks",
    "blocks_from_events",
    "load_events",
    "make_schedule",
    "summarize_by_condition",
]
