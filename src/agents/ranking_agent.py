from __future__ import annotations

import json
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from src.config import AppConfig
from src.models import CandidateDocument


class RankingAgent:

    def __init__(self, config: AppConfig):

        self.llm = ChatOllama(
            model=config.llm_model,
            temperature=0.1,
        )

        self.output_parser = StrOutputParser()

    def rank(
        self,
        candidate: CandidateDocument,
        job_description: str,
        context: str,
    ) -> CandidateDocument:

        prompt = ChatPromptTemplate.from_template(
            """
You are a Resume Ranking Agent.

Evaluate the candidate against the Job Description.

Use ONLY the retrieved resume evidence.

Return ONLY valid JSON.

{{
    "score": number,
    "strengths": [],
    "risks": [],
    "summary": ""
}}

Score must be from 0 to 10, where 10 is the strongest match.

Job Description:

{job_description}

Candidate:

{candidate}

Retrieved Resume Evidence:

{context}
"""
        )

        chain = prompt | self.llm | self.output_parser

        response = chain.invoke(
            {
                "job_description": job_description[:8000],
                "candidate": self._candidate_brief(candidate),
                "context": context,
            }
        )

        data = self._extract_json(response)

        candidate.score = self._clamp_score(
            data.get("score", response)
        )

        candidate.strengths = self._as_list(
            data.get("strengths")
        )

        candidate.risks = self._as_list(
            data.get("risks")
        )

        candidate.summary = (
            data.get("summary")
            or candidate.summary
        )

        return candidate

    def _extract_json(self, text):

        try:
            return json.loads(text)

        except json.JSONDecodeError:

            match = re.search(
                r"\{.*\}",
                text,
                flags=re.DOTALL,
            )

            if match:

                try:
                    return json.loads(match.group())

                except json.JSONDecodeError:
                    pass

        return {}

    def _candidate_brief(self, candidate):

        return "\n".join(
            [
                f"Name: {candidate.name}",
                f"Experience: {candidate.experience}",
                f"Seniority: {candidate.seniority}",
                f"Skills: {', '.join(candidate.skills)}",
                f"Summary: {candidate.summary}",
            ]
        )

    def _as_list(self, value):

        if value is None:
            return []

        if isinstance(value, list):
            return [
                str(item).strip()
                for item in value
                if str(item).strip()
            ]

        if isinstance(value, str):
            return [
                item.strip()
                for item in re.split(r"[,;\n]", value)
                if item.strip()
            ]

        return []

    def _clamp_score(self, value):

        if isinstance(value, str):
            fraction_match = re.search(
                r"(-?\d+(?:\.\d+)?)\s*/\s*(10|100)\b",
                value,
            )
            if fraction_match:
                numerator = float(fraction_match.group(1))
                denominator = float(fraction_match.group(2))
                score = (numerator / denominator) * 10
                return self._format_score(score)
            else:
                match = re.search(
                    r"(?:score|match score)\D*(-?\d+(?:\.\d+)?)",
                    value,
                    flags=re.IGNORECASE,
                ) or re.search(r"-?\d+(?:\.\d+)?", value)
                if not match:
                    return 0
                value = match.group(1) if match.lastindex else match.group(0)

        try:
            score = float(value)

        except (TypeError, ValueError):
            return 0

        if score > 10:
            score /= 10

        return self._format_score(score)

    def _format_score(self, score):

        score = max(0, min(10, score))
        score = round(score, 1)

        if score.is_integer():
            return int(score)

        return score
