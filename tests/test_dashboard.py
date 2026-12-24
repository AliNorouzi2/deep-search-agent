from streamlit.testing.v1 import AppTest


def _dash(db_path):
    def script(db_path):
        from observability.dashboard import render_dashboard
        render_dashboard(db_path)
    return AppTest.from_function(script, args=(db_path,), default_timeout=30)


SECTIONS = ("Overview", "Executions", "Trace Explorer", "LLM Analytics", "Errors", "History")


def test_dashboard_with_empty_database(tmp_path):
    at = _dash(str(tmp_path / "empty.db"))
    at.run()
    for section in SECTIONS:
        at.radio(key="obs_section").set_value(section).run()
        assert not at.exception, (section, at.exception)
        assert not at.metric or section == "LLM Analytics", "no fabricated numbers on an empty DB"
        assert not at.error
    # an empty DB shows explanatory messages, not charts
    at.radio(key="obs_section").set_value("Overview").run()
    assert any("No monitoring data" in i.value for i in at.info)


def test_dashboard_trace_explorer_and_error_link(obs):
    import pytest
    with pytest.raises(RuntimeError):
        with obs.trace("research_workflow") as root:
            with obs.agent("Planner", "select_source"):
                pass
            with obs.agent("OutputDesigner", "generate_article"):
                raise RuntimeError("model crashed")
    obs.flush()
    at = _dash(obs.config.db_path)
    at.run()
    at.radio(key="obs_section").set_value("Errors").run()
    assert not at.exception
    open_buttons = [b for b in at.button if b.label == "Open trace"]
    assert open_buttons
    open_buttons[0].click().run()
    assert not at.exception
    assert at.radio(key="obs_section").value == "Trace Explorer"
    assert at.text_input(key="obs_trace_input").value == root.trace_id
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Status"] == "failed" and metrics["Spans"] == "3"
    html = "\n".join(m.value for m in at.markdown)
    assert "Planner.select_source" in html and "OutputDesigner.generate_article" in html
