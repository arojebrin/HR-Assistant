from __future__ import annotations

import json
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from src.config import AppConfig
from src.models import CandidateDocument


class QuestionAgent:

    def __init__(self, config: AppConfig):

        self.llm = ChatOllama(
            model=config.llm_model,
            temperature=0.1,
        )

        self.output_parser = StrOutputParser()

    def generate(
        self,
        candidate: CandidateDocument,
        job_description: str,
        context: str,
    ) -> CandidateDocument:

        prompt = ChatPromptTemplate.from_template(
            """
You are a Technical Interview Question Generator Agent.

Your task is to generate interview questions based ONLY on the
candidate's resume and the retrieved resume evidence.

Rules:

- Generate exactly 6 questions.
- Questions should test the candidate's real skills.
- Include coding, project, and conceptual questions.
- Do not ask generic HR questions.
- Return each question as plain text, not as an object.

Return ONLY valid JSON.

{{
    "questions": [
        "...",
        "...",
        "...",
        "...",
        "...",
        "..."
    ]
}}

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

        candidate.questions = self._as_list(
            data.get("questions")
        )[:6]

        return candidate

    def _extract_json(self, text: str):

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

    def _candidate_brief(self, candidate: CandidateDocument):

        return "\n".join(
            [
                f"Name: {candidate.name}",
                f"Experience: {candidate.experience}",
                f"Seniority: {candidate.seniority}",
                f"Skills: {', '.join(candidate.skills)}",
                f"Summary: {candidate.summary}",
                f"Strengths: {', '.join(candidate.strengths)}",
                f"Risks: {', '.join(candidate.risks)}",
            ]
        )

    def _as_list(self, value):

        if value is None:
            return []

        if isinstance(value, list):
            return [
                self._as_question_text(item)
                for item in value
                if self._as_question_text(item)
            ]

        if isinstance(value, str):
            return [
                item.strip()
                for item in re.split(r"[,;\n]", value)
                if item.strip()
            ]

        return []

    def _as_question_text(self, value):

        if value is None:
            return ""

        if isinstance(value, str):
            return value.strip()

        if isinstance(value, dict):
            question = (
                value.get("question")
                or value.get("text")
                or value.get("prompt")
                or ""
            )
            question = str(question).strip()
            question_type = str(value.get("type") or "").strip()

            if question and question_type:
                return f"{question_type}: {question}"

            if question:
                return question

        return str(value).strip()
