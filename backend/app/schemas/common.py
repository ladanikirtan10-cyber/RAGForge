"""Shared building blocks."""

from typing import Annotated, Generic, TypeVar

from fastapi import Query
from pydantic import BaseModel, ConfigDict, StringConstraints

Item = TypeVar("Item")

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Limit = Annotated[int, Query(ge=1, le=100, description="Items per page")]
Offset = Annotated[int, Query(ge=0, le=1_000_000_000, description="Items to skip")]


class Request(BaseModel):
    """Base of request bodies. Unknown fields are refused, so a typo is not silently ignored."""

    model_config = ConfigDict(extra="forbid")


class Response(BaseModel):
    """Base of responses, filled from database rows or engine objects."""

    model_config = ConfigDict(from_attributes=True, protected_namespaces=())


class Page(BaseModel, Generic[Item]):
    """One page of a list."""

    items: list[Item]
    total: int
    limit: int
    offset: int


class ErrorDetail(BaseModel):
    """What went wrong."""

    code: str
    message: str
    details: object | None = None


class ErrorResponse(BaseModel):
    """The body of every error."""

    error: ErrorDetail
