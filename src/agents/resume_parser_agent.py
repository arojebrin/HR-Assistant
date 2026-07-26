from __future__ import annotations

import json
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from src.config import AppConfig
from src.models import CandidateDocument


class ResumeParserAgent:

    def __init__(self, config: AppConfig):

        self.llm = ChatOllama(
            model=config.llm_model,
            temperature=0.1,
        )

        self.output_parser = StrOutputParser()

    def parse(self, candidate: CandidateDocument) -> CandidateDocument:

        prompt = ChatPromptTemplate.from_template(
            """
You are a Resume Parser Agent.

Extract structured information.

Return ONLY valid JSON.

Keys:

name
email
phone
summary
experience
seniority
skills

Resume:

{resume}
"""
        )

        chain = prompt | self.llm | self.output_parser

        response = chain.invoke(
            {
                "resume": candidate.raw_text[:12000]
            }
        )

        data = self._extract_json(response)

        candidate.name = data.get("name") or self._guess_name(candidate.file_name)
        candidate.email = data.get("email")
        candidate.phone = data.get("phone")
        candidate.summary = data.get("summary", "")
        candidate.experience = self._format_experience(data.get("experience"))
        candidate.seniority = self._as_text(data.get("seniority"))
        candidate.skills = self._as_list(data.get("skills"))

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
                    return json.loads(match.group(0))

                except json.JSONDecodeError:
                    pass

        return {}

    def _as_list(self, value):

        if value is None:
            return []

        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]

        if isinstance(value, str):
            return [
                item.strip()
                for item in re.split(r"[,;\n]", value)
                if item.strip()
            ]

        return []

    def _as_text(self, value):

        if value is None:
            return ""

        if isinstance(value, str):
            return value.strip()

        if isinstance(value, list):
            return "; ".join(self._as_text(v) for v in value if self._as_text(v))

        if isinstance(value, dict):
            return "; ".join(
                f"{self._clean_label(key)}: {self._as_text(item)}"
                for key, item in value.items()
                if self._as_text(item)
            )

        return str(value)

    def _format_experience(self, value):

        if value is None:
            return ""

        if isinstance(value, str):
            return value.strip()

        if isinstance(value, list):
            return "; ".join(
                formatted
                for item in value
                if (formatted := self._format_experience(item))
            )

        if isinstance(value, dict):
            title = self._first_present(
                value,
                "title",
                "role",
                "position",
                "job_title",
            )
            company = self._first_present(
                value,
                "company",
                "organization",
                "employer",
                "institution",
            )
            dates = self._first_present(
                value,
                "dates",
                "duration",
                "period",
                "years",
            )
            location = self._first_present(value, "location")
            description = self._first_present(
                value,
                "description",
                "responsibilities",
                "summary",
            )

            headline_parts = []
            if title and company:
                headline_parts.append(f"{title} at {company}")
            else:
                headline_parts.extend(part for part in [title, company] if part)

            headline_parts.extend(part for part in [location, dates] if part)
            headline = " - ".join(headline_parts)

            if isinstance(description, list):
                description = ", ".join(str(item).strip() for item in description if str(item).strip())

            if headline and description:
                return f"{headline}: {description}"

            return headline or self._as_text(value)

        return self._as_text(value)

    def _first_present(self, value, *keys):

        for key in keys:
            item = value.get(key)
            if item:
                return self._as_text(item)

        return ""

    def _clean_label(self, value):

        return str(value).replace("_", " ").strip().title()

    def _guess_name(self, filename):

        stem = re.sub(
            r"[_-]+",
            " ",
            filename.rsplit(".", 1)[0],
        )

        return stem.title()
