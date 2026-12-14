import pytest
from types import SimpleNamespace

from langgraph.types import Command

from src.agent import graph as agent_graph
from src.agent.graph import ambiguous, clarify_node, fetch_node, plan_node, should_retry


def test_data_analyst_bangalore_is_clear():
    needs, questions = ambiguous({"role": "Data Analyst", "location": "Bangalore"})
    assert needs is False
    assert questions == []


def test_engineer_texas_is_ambiguous():
    needs, questions = ambiguous({"role": "Engineer", "location": "Texas"})
    assert needs is True
    assert len(questions) == 2


def test_clarification_does_not_duplicate_role_already_in_answer(monkeypatch):
    monkeypatch.setattr(
        agent_graph,
        "interrupt",
        lambda payload: {"answer_1": "Artificial Engineer"},
    )

    result = clarify_node({
        "request": {"role": "Engineer", "location": "Germany"},
    })

    assert result["request"]["role"] == "Artificial Engineer"


def test_search_retry_routes_stop_after_two_broadenings():
    state = {
        "search_plan": {"target_postings": 30},
        "postings": [],
    }

    assert should_retry({**state, "retry_count": 0}) == "broaden"
    assert should_retry({**state, "retry_count": 1}) == "broaden"
    assert should_retry({**state, "retry_count": 2}) == "analyze"


def test_plan_executes_the_model_selected_jobs_tool(monkeypatch):
    class Model:
        def bind_tools(self, tools):
            assert any(tool.name == "search_jobs" for tool in tools)
            return self

        def invoke(self, prompt):
            return SimpleNamespace(tool_calls=[{
                "args": {"title": "Software Engineer", "location": "Austin", "broad": False}
            }])

    calls = []

    class Tool:
        name = "search_jobs"

        def invoke(self, args):
            calls.append(args)
            return [{"id": "p1", "title": args["title"], "url": "https://example.test/1"}]

    monkeypatch.setattr(agent_graph, "create_chat_model", lambda: Model())
    monkeypatch.setattr(agent_graph, "search_jobs", Tool())

    result = plan_node({"request": {"role": "Engineer", "location": "Texas"}})

    assert calls == [{"title": "Software Engineer", "location": "Austin", "broad": False}]
    assert result["tool_call_executed"] is True
    assert result["postings"][0]["id"] == "p1"


def test_search_retry_queries_change_and_stop_after_two_broadenings(monkeypatch):
    calls = []

    class Tool:
        name = "search_jobs"

        def invoke(self, args):
            calls.append(args)
            return []

    monkeypatch.setattr(agent_graph, "search_jobs", Tool())
    state = {
        "search_plan": {"title_variants": ["Data Analyst"], "location": "Bangalore"},
        "postings": [],
        "tool_call_executed": False,
    }

    for retry in range(3):
        fetch_node({**state, "retry_count": retry})

    assert [call["broadening_level"] for call in calls] == [0, 1, 2]
    assert all(call["location"] == "Bangalore" for call in calls)
    assert should_retry({"search_plan": {"target_postings": 30}, "postings": [], "retry_count": 2}) == "analyze"


def test_model_call_failure_records_safe_actionable_diagnostic_and_falls_back(monkeypatch, caplog):
    class Model:
        def bind_tools(self, tools):
            return self

        def invoke(self, prompt):
            raise RuntimeError(
                "Error 404: model_not_found: configured Groq model unavailable; "
                "authorization gsk_example_secret"
            )

    class Tool:
        name = "search_jobs"

        def invoke(self, args):
            return [{"id": "p1", "title": args["title"], "url": "https://example.test/1"}]

    monkeypatch.setattr(agent_graph, "create_chat_model", lambda: Model())
    monkeypatch.setattr(agent_graph, "search_jobs", Tool())
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_example_secret")

    result = plan_node({"request": {"role": "Data Analyst", "location": "Bangalore"}})

    assert result["tool_call_executed"] is False
    assert result["postings"] == []
    assert "model_not_found" in result["run_warnings"][0]
    assert "404" in result["run_warnings"][0]
    assert "gsk_example_secret" not in result["run_warnings"][0]
    assert "deterministic search fallback" in result["run_warnings"][0].lower()


def test_provider_initialization_failure_is_reported_before_deterministic_fallback(monkeypatch):
    def initialize_model():
        raise RuntimeError("Groq provider initialization failed")

    class Tool:
        name = "search_jobs"

        def invoke(self, args):
            return []

    monkeypatch.setattr(agent_graph, "create_chat_model", initialize_model)
    monkeypatch.setattr(agent_graph, "search_jobs", Tool())

    result = plan_node({"request": {"role": "Data Analyst", "location": "Bangalore"}})

    assert result["tool_call_executed"] is False
    assert any("initialization" in note.lower() for note in result["run_warnings"])
    assert any("deterministic search fallback" in note.lower() for note in result["run_warnings"])


def test_not_found_error_records_model_hint_and_redacts_provider_key(monkeypatch):
    class NotFoundError(Exception):
        pass

    class Model:
        def bind_tools(self, tools):
            return self

        def invoke(self, prompt):
            raise NotFoundError(
                "Error 404: model_not_found at /openai/v1/openai/v1/chat/completions "
                "authorization gsk_example_secret"
            )

    class Tool:
        name = "search_jobs"

        def invoke(self, args):
            return []

    monkeypatch.setattr(agent_graph, "create_chat_model", lambda: Model())
    monkeypatch.setattr(agent_graph, "search_jobs", Tool())
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_example_secret")

    result = plan_node({"request": {"role": "Data Analyst", "location": "Bangalore"}})
    warning = " ".join(result["run_warnings"])

    assert result["tool_call_executed"] is False
    assert "NotFoundError" in warning
    assert "model_not_found" in warning
    assert "GROQ_MODEL" in warning
    assert "gsk_example_secret" not in warning


def test_tool_execution_logs_safe_arguments_and_result_count(monkeypatch, caplog):
    import logging

    class Model:
        model = "test-model"

        def bind_tools(self, tools):
            return self

        def invoke(self, prompt):
            return SimpleNamespace(tool_calls=[{
                "args": {"title": "Data Analyst", "location": "Bangalore"}
            }])

    class Tool:
        name = "search_jobs"

        def invoke(self, args):
            return [
                {"id": "p1", "title": args["title"], "url": "https://example.test/1"},
                {"id": "p2", "title": args["title"], "url": "https://example.test/2"},
            ]

    monkeypatch.setattr(agent_graph, "create_chat_model", lambda: Model())
    monkeypatch.setattr(agent_graph, "search_jobs", Tool())
    monkeypatch.setenv("GROQ_API_KEY", "gsk_example_secret")

    with caplog.at_level(logging.INFO, logger="src.agent.graph"):
        result = plan_node({"request": {"role": "Data Analyst", "location": "Bangalore"}})

    assert result["tool_call_executed"] is True
    assert "search_jobs" in caplog.text
    assert "Data Analyst" in caplog.text
    assert "Bangalore" in caplog.text
    assert "2" in caplog.text
    assert "gsk_example_secret" not in caplog.text


def test_compiled_graph_is_reused_and_resumes_same_thread(monkeypatch):
    agent_graph.get_graph.cache_clear()
    monkeypatch.setattr(agent_graph, "create_chat_model", lambda: None)

    class Tool:
        name = "search_jobs"

        def invoke(self, args):
            return []

    monkeypatch.setattr(agent_graph, "search_jobs", Tool())

    graph = agent_graph.get_graph()
    assert graph is agent_graph.get_graph()

    config = {"configurable": {"thread_id": "resume-test-123"}}
    paused = graph.invoke(
        {"request": {"role": "Engineer", "location": "Texas"}},
        config,
    )
    assert paused["__interrupt__"]

    resumed = graph.invoke(
        Command(resume={"answer_1": "Software", "answer_2": "Austin"}),
        config,
    )

    assert resumed["brief"]["hiring_outlook"] == "Competitive"
    assert any("Answers:" in note for note in resumed["brief"]["run_notes"])
    assert any("deterministic search fallback" in note.lower() for note in resumed["brief"]["run_notes"])
    assert resumed["request"]["role"] == "Software Engineer"
    assert resumed["request"]["location"] == "Austin"


@pytest.mark.parametrize("role_answer", ["", "not sure", "Engineer"])
def test_vague_role_answer_reasks_only_unresolved_question_on_same_thread(monkeypatch, role_answer):
    agent_graph.get_graph.cache_clear()
    monkeypatch.setattr(agent_graph, "create_chat_model", lambda: None)

    class Tool:
        name = "search_jobs"

        def invoke(self, args):
            return []

    monkeypatch.setattr(agent_graph, "search_jobs", Tool())
    graph = agent_graph.build_graph()
    config = {"configurable": {"thread_id": "clarify-repeat-test"}}

    paused = graph.invoke(
        {"request": {"role": "Engineer", "location": "Texas"}},
        config,
    )
    first_resume = graph.invoke(
        Command(resume={"answer_1": role_answer, "answer_2": "Austin"}),
        config,
    )

    assert first_resume["__interrupt__"]
    pending = first_resume["__interrupt__"][0].value["questions"]
    assert pending == ["Which discipline or specialization do you mean for this role?"]

    resumed = graph.invoke(Command(resume={"answer_1": "Software"}), config)

    assert resumed["request"]["role"] == "Software Engineer"
    assert resumed["request"]["location"] == "Austin"
    assert resumed["answers"]["role_specialization"] == "Software"
    assert resumed["answers"]["location"] == "Austin"
    assert paused["__interrupt__"]


def test_whole_state_answer_resolves_scope_without_replacing_location(monkeypatch):
    agent_graph.get_graph.cache_clear()
    monkeypatch.setattr(agent_graph, "create_chat_model", lambda: None)

    class Tool:
        name = "search_jobs"

        def invoke(self, args):
            return []

    monkeypatch.setattr(agent_graph, "search_jobs", Tool())
    graph = agent_graph.build_graph()
    config = {"configurable": {"thread_id": "whole-state-test"}}

    graph.invoke(
        {"request": {"role": "Engineer", "location": "Texas"}},
        config,
    )
    first_resume = graph.invoke(
        Command(resume={"answer_1": "Software", "answer_2": ""}),
        config,
    )
    pending = first_resume["__interrupt__"][0].value["questions"]
    assert pending == ["Do you mean a specific city or the whole state?"]
    resumed = graph.invoke(Command(resume={"answer_1": "whole state"}), config)

    assert resumed["request"]["role"] == "Software Engineer"
    assert resumed["request"]["location"] == "Texas"
    assert resumed["answers"]["location_scope"] == "whole state"


def test_model_selected_tool_results_flow_through_the_graph_without_refetch(monkeypatch):
    agent_graph.get_graph.cache_clear()

    class Model:
        def bind_tools(self, tools):
            return self

        def invoke(self, prompt):
            if "Plan real job searches" in prompt:
                return SimpleNamespace(tool_calls=[{
                    "args": {"title": "Data Analyst", "location": "Bangalore", "broad": False}
                }])
            return {
                "findings": [
                    {
                        "dimension": "demand",
                        "finding": "The supplied sample contains Data Analyst postings.",
                        "evidence_posting_ids": ["posting-0"],
                    },
                    {
                        "dimension": "compensation",
                        "finding": "No salary fields were disclosed in the supplied sample.",
                        "evidence_posting_ids": [],
                    },
                    {
                        "dimension": "skills",
                        "finding": "The supplied descriptions mention SQL.",
                        "evidence_posting_ids": ["posting-0"],
                    },
                ]
            }

        def with_structured_output(self, schema):
            assert schema.__name__ == "LLMBatchAnalysis"
            return self

    class Tool:
        name = "search_jobs"

        def __init__(self):
            self.calls = []

        def invoke(self, args):
            self.calls.append(args)
            return [
                {
                    "id": f"posting-{index}",
                    "title": "Data Analyst",
                    "company": f"Employer {index}",
                    "location": "Bangalore",
                    "url": f"https://example.test/{index}",
                    "created": None,
                    "salary_min": None,
                    "salary_max": None,
                    "currency": None,
                    "salary_period": None,
                    "description": "SQL",
                }
                for index in range(30)
            ]

    tool = Tool()
    monkeypatch.setattr(agent_graph, "create_chat_model", lambda: Model())
    monkeypatch.setattr(agent_graph, "search_jobs", tool)

    result = agent_graph.build_graph().invoke(
        {"request": {"role": "Data Analyst", "location": "Bangalore"}},
        {"configurable": {"thread_id": "tool-flow-test"}},
    )

    assert len(tool.calls) == 1
    assert "30 deduplicated postings" in result["brief"]["insights"][0]["finding"]
    assert any("Model selected and executed" in note for note in result["brief"]["run_notes"])
    assert any("LLM analyzed postings" in note for note in result["brief"]["run_notes"])
