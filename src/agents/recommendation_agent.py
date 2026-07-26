from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from src.config import AppConfig
from src.models import CandidateDocument


class RecommendationAgent:

    def __init__(self, config: AppConfig):

        self.llm = ChatOllama(
            model=config.llm_model,
            temperature=0.1,
        )

        self.output_parser = StrOutputParser()

    def recommend(
        self,
        job_description: str,
        candidates: list[CandidateDocument],
    ) -> str:

        ranked = sorted(
            candidates,
            key=lambda candidate: candidate.score,
            reverse=True,
        )

        prompt = ChatPromptTemplate.from_template(
            """
You are a Hiring Recommendation Agent.

Your job is to compare all candidates and recommend the best one.

Rules:

- Compare candidates objectively.
- Mention strengths.
- Mention weaknesses.
- Recommend ONE candidate with the highest match score.
- Explain why.
- Mention any concerns.
- Treat Score as a 0 to 10 match score.

Job Description:

{job_description}

Candidate Summaries:

{candidates}
"""
        )

        chain = prompt | self.llm | self.output_parser

        return chain.invoke(
            {
                "job_description": job_description[:8000],
                "candidates": "\n\n".join(
                    self._candidate_brief(candidate)
                    for candidate in ranked
                ),
            }
        ).strip()

    def _candidate_brief(
        self,
        candidate: CandidateDocument,
    ) -> str:

        return "\n".join(
            [
                f"Name: {candidate.name}",
                f"Score: {candidate.score}/10",
                f"Experience: {candidate.experience}",
                f"Seniority: {candidate.seniority}",
                f"Skills: {', '.join(candidate.skills)}",
                f"Summary: {candidate.summary}",
                f"Strengths: {', '.join(candidate.strengths)}",
                f"Risks: {', '.join(candidate.risks)}",
            ]
        )
