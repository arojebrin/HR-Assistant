from __future__ import annotations

from src.config import AppConfig
from src.models import CandidateDocument

from src.agents.resume_parser_agent import ResumeParserAgent
from src.agents.rag_agent import RAGAgent
from src.agents.ranking_agent import RankingAgent
from src.agents.question_agent import QuestionAgent
from src.agents.recommendation_agent import RecommendationAgent


class HRAssistant:

    def __init__(self, config: AppConfig):

        self.parser = ResumeParserAgent(config)

        self.rag = RAGAgent(config)

        self.ranker = RankingAgent(config)

        self.question = QuestionAgent(config)

        self.recommendation = RecommendationAgent(config)

    def analyze(
        self,
        job_description: str,
        resumes: list[CandidateDocument],
    ):

        # ----------------------------
        # Agent 1 : Resume Parser
        # ----------------------------

        parsed_candidates = []

        for resume in resumes:

            parsed = self.parser.parse(resume)

            parsed_candidates.append(parsed)

        # ----------------------------
        # Agent 2 : Build RAG Index
        # ----------------------------

        vector_store = self.rag.build_index(
            parsed_candidates
        )

        # ----------------------------
        # Agent 3 & 4
        # Ranking + Question Generation
        # ----------------------------

        for candidate in parsed_candidates:

            ranking_context = self.rag.retrieve_context(
                vector_store,
                candidate,
                f"""
Evidence that this candidate matches
the following Job Description.

{job_description}
""",
            )

            self.ranker.rank(
                candidate,
                job_description,
                ranking_context,
            )

            question_context = self.rag.retrieve_context(
                vector_store,
                candidate,
                """
Technical skills

Projects

Tools

Architecture

Missing skills
""",
            )

            self.question.generate(
                candidate,
                job_description,
                question_context,
            )

        # ----------------------------
        # Agent 5
        # ----------------------------

        recommendation = self.recommendation.recommend(
            job_description,
            parsed_candidates,
        )

        return parsed_candidates, recommendation