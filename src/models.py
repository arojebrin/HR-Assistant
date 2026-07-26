from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CandidateDocument:
    file_name: str
    raw_text: str
    name: str = "Unknown Candidate"
    email: str | None = None
    phone: str | None = None
    summary: str = ""
    experience: str = ""
    seniority: str = ""
    skills: list[str] = field(default_factory=list)
    strengths: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    score: int = 0
    questions: list[str] = field(default_factory=list)
