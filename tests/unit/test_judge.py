import pytest

from evaluation.metrics import AnswerJudge
from rag_engine.generation import ChatMessage


class JudgeLLM:
    name = "judge"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts: list[list[ChatMessage]] = []

    def generate(self, messages, config):
        self.prompts.append(messages)
        return self.replies.pop(0)


def test_faithfulness_is_the_share_of_supported_sentences():
    llm = JudgeLLM("Yes.", "no, it is not", "YES")
    score = AnswerJudge(llm).faithfulness("Oil it [1]. It is red [2]. Use 3.5 bar.", ["passage"])
    assert score == pytest.approx(2 / 3)
    assert "Use 3.5 bar." in llm.prompts[2][-1].content
    assert "[1]" not in llm.prompts[0][-1].content


def test_context_relevance_is_the_share_of_useful_passages():
    assert AnswerJudge(JudgeLLM("yes", "no")).context_relevance("q", ["a", "b"]) == 1 / 2


def test_single_verdicts():
    assert AnswerJudge(JudgeLLM("no")).answer_relevance("q", "a") == 0
    assert AnswerJudge(JudgeLLM("yes")).answer_correctness("q", "a", "expected") == 1


def test_replies_that_are_not_verdicts_are_left_out():
    assert AnswerJudge(JudgeLLM("Hmm", "yes")).context_relevance("q", ["a", "b"]) == 1
    assert AnswerJudge(JudgeLLM("Perhaps")).answer_relevance("q", "a") is None
    assert AnswerJudge(JudgeLLM()).faithfulness("", ["p"]) is None
