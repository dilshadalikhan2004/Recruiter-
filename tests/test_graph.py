from src.agent.graph import ambiguous


def test_data_analyst_bangalore_is_clear():
    needs, questions = ambiguous({"role": "Data Analyst", "location": "Bangalore"})
    assert needs is False
    assert questions == []


def test_engineer_texas_is_ambiguous():
    needs, questions = ambiguous({"role": "Engineer", "location": "Texas"})
    assert needs is True
    assert len(questions) == 2
