from benchmarks.task_quality import excessive_tool_failure, tool_efficiency_warning


def test_small_tool_overage_is_efficiency_warning_not_hard_failure():
    assert excessive_tool_failure("bash_fact", 5) == ""
    assert tool_efficiency_warning("bash_fact", 5) == "tool_execution_count 5 exceeded efficiency target 4"


def test_large_tool_overage_remains_hard_failure():
    assert excessive_tool_failure("fix_test_minimal", 184) == "tool_execution_count 184 exceeded limit 32"
    assert tool_efficiency_warning("fix_test_minimal", 184) == ""
