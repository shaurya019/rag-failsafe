"""LLM + retriever singletons.

Kept thin and replaceable so tests can swap in fakes via dependency injection.
"""
from __future__ import annotations

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import BaseModel, Field

from app.core.config import settings


# --- Structured-output schemas used by the graders -----------------------

class DocRelevance(BaseModel):
    """Yes/no grade of a single doc's relevance to the question."""
    binary_score: str = Field(description="'yes' if relevant, 'no' otherwise")


class Groundedness(BaseModel):
    """Whether the generation is supported by the retrieved docs."""
    binary_score: str = Field(description="'yes' if grounded in docs, 'no' if hallucinated")


class AnswerUsefulness(BaseModel):
    """Whether the generation actually answers the question."""
    binary_score: str = Field(description="'yes' if the answer addresses the question, 'no' otherwise")


# --- Singletons ----------------------------------------------------------

@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    return ChatOpenAI(
        model=settings.llm_model,
        temperature=0,
        timeout=settings.llm_timeout_s,
        api_key=settings.openai_api_key,
    )


@lru_cache(maxsize=1)
def get_retriever() -> VectorStoreRetriever:
    embeddings = OpenAIEmbeddings(
        model=settings.embed_model,
        api_key=settings.openai_api_key,
    )
    vs = Chroma(
        collection_name="rag-corpus",
        embedding_function=embeddings,
        persist_directory="./.chroma",
    )
    return vs.as_retriever(search_kwargs={"k": settings.top_k})


# --- Prompts -------------------------------------------------------------

DOC_GRADER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict grader. Decide if the retrieved document is relevant to the user's question. "
     "If the document contains keywords or semantic meaning related to the question, answer 'yes'. "
     "Otherwise 'no'. Respond ONLY with the JSON schema."),
    ("human", "Question:\n{question}\n\nDocument:\n{document}"),
])

GROUNDEDNESS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict grader. Decide if the answer is grounded in / supported by the documents. "
     "If every factual claim in the answer can be supported by the documents, answer 'yes'. "
     "Otherwise 'no'."),
    ("human", "Documents:\n{documents}\n\nAnswer:\n{generation}"),
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict grader. Decide if the answer addresses the user's question. "
     "Answer 'yes' or 'no' only."),
    ("human", "Question:\n{question}\n\nAnswer:\n{generation}"),
])

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You rewrite questions to optimize them for retrieval. "
     "Look at the input and reason about underlying semantic intent. "
     "Return ONLY the rewritten question, nothing else."),
    ("human", "Original question:\n{question}"),
])

GENERATE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant. Answer the question using ONLY the provided context. "
     "If the context does not contain the answer, say you don't know. Be concise."),
    ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
])
