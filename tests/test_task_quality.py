from benchmarks.task_quality import (
    DEFAULT_TOOL_EXECUTION_LIMIT,
    TOOL_EXECUTION_LIMITS,
    excessive_tool_failure,
    tool_efficiency_penalty,
    tool_efficiency_warning,
)


class TestToolEfficiencyWarning:
    def test_within_limit_returns_empty(self):
        assert tool_efficiency_warning("bash_fact", 4) == ""

    def test_small_overage_returns_warning(self):
        result = tool_efficiency_warning("bash_fact", 5)
        assert "5" in result
        assert "4" in result
        assert "exceeded efficiency target" in result

    def test_large_overage_returns_empty_because_excessive_failure_takes_over(self):
        assert tool_efficiency_warning("fix_test_minimal", 184) == ""

    def test_zero_count_returns_empty(self):
        assert tool_efficiency_warning("bash_fact", 0) == ""

    def test_negative_count_returns_empty(self):
        assert tool_efficiency_warning("bash_fact", -1) == ""

    def test_none_count_returns_empty(self):
        assert tool_efficiency_warning("bash_fact", None) == ""

    def test_unknown_task_uses_default_limit(self):
        assert tool_efficiency_warning("unknown_task", 64) == ""
        assert tool_efficiency_warning("unknown_task", 65) != ""

    def test_none_task_name_uses_default_limit(self):
        assert tool_efficiency_warning(None, 64) == ""
        assert tool_efficiency_warning(None, 65) != ""

    def test_string_count_parsed(self):
        assert tool_efficiency_warning("bash_fact", "4") == ""
        assert tool_efficiency_warning("bash_fact", "5") != ""

    def test_bool_count_returns_empty(self):
        assert tool_efficiency_warning("bash_fact", True) == ""
        assert tool_efficiency_warning("bash_fact", False) == ""


class TestExcessiveToolFailure:
    def test_within_limit_returns_empty(self):
        assert excessive_tool_failure("bash_fact", 4) == ""

    def test_small_overage_returns_empty(self):
        assert excessive_tool_failure("bash_fact", 5) == ""

    def test_at_hard_limit_plus_quarter_returns_message(self):
        limit = TOOL_EXECUTION_LIMITS["fix_test_minimal"]
        hard = limit + max(2, limit // 4)
        result = excessive_tool_failure("fix_test_minimal", hard + 1)
        assert "exceeded limit" in result

    def test_large_overage_returns_message(self):
        result = excessive_tool_failure("fix_test_minimal", 184)
        assert "184" in result
        assert "32" in result
        assert "exceeded limit" in result

    def test_zero_count_returns_empty(self):
        assert excessive_tool_failure("bash_fact", 0) == ""

    def test_negative_count_returns_empty(self):
        assert excessive_tool_failure("bash_fact", -1) == ""

    def test_none_count_returns_empty(self):
        assert excessive_tool_failure("bash_fact", None) == ""

    def test_unknown_task_uses_default_limit(self):
        default_hard = DEFAULT_TOOL_EXECUTION_LIMIT + max(2, DEFAULT_TOOL_EXECUTION_LIMIT // 4)
        assert excessive_tool_failure("unknown_task", default_hard) == ""
        assert excessive_tool_failure("unknown_task", default_hard + 1) != ""


class TestToolEfficiencyPenalty:
    def test_within_limit_no_penalty(self):
        assert tool_efficiency_penalty("bash_fact", 4) is False

    def test_over_limit_penalty(self):
        assert tool_efficiency_penalty("bash_fact", 5) is True

    def test_zero_no_penalty(self):
        assert tool_efficiency_penalty("bash_fact", 0) is False

    def test_none_no_penalty(self):
        assert tool_efficiency_penalty("bash_fact", None) is False

    def test_unknown_task_uses_default(self):
        assert tool_efficiency_penalty("unknown_task", DEFAULT_TOOL_EXECUTION_LIMIT) is False
        assert tool_efficiency_penalty("unknown_task", DEFAULT_TOOL_EXECUTION_LIMIT + 1) is True

    def test_string_count_parsed(self):
        assert tool_efficiency_penalty("bash_fact", "5") is True
        assert tool_efficiency_penalty("bash_fact", "4") is False


class TestHardLimitCalculation:
    def test_hard_limit_for_small_limit(self):
        from benchmarks.task_quality import _hard_tool_execution_limit

        assert _hard_tool_execution_limit(4) == 6
        assert _hard_tool_execution_limit(6) == 8

    def test_hard_limit_for_large_limit(self):
        from benchmarks.task_quality import _hard_tool_execution_limit

        assert _hard_tool_execution_limit(32) == 40
        assert _hard_tool_execution_limit(80) == 100
        assert _hard_tool_execution_limit(96) == 120


class TestTaskLimits:
    def test_all_known_tasks_have_limits(self):
        assert len(TOOL_EXECUTION_LIMITS) > 0

    def test_simple_tasks_have_low_limits(self):
        assert TOOL_EXECUTION_LIMITS["read_value"] <= 8
        assert TOOL_EXECUTION_LIMITS["bash_fact"] <= 8
        assert TOOL_EXECUTION_LIMITS["grep_symbol"] <= 8

    def test_complex_tasks_have_higher_limits(self):
        assert TOOL_EXECUTION_LIMITS["fix_test"] > TOOL_EXECUTION_LIMITS["bash_fact"]
        assert TOOL_EXECUTION_LIMITS["repo_config_repair"] > TOOL_EXECUTION_LIMITS["edit_file"]

    def test_default_is_higher_than_simple_limits(self):
        assert DEFAULT_TOOL_EXECUTION_LIMIT >= max(
            v for k, v in TOOL_EXECUTION_LIMITS.items() if "read" in k or "bash_fact" in k
        )


class TestEdgeCases:
    def test_empty_string_task_name(self):
        assert excessive_tool_failure("", 100) != ""
        assert tool_efficiency_warning("", 65) != ""

    def test_float_count_rejected(self):
        assert tool_efficiency_warning("bash_fact", 4.5) == ""

    def test_dict_count_rejected(self):
        assert tool_efficiency_warning("bash_fact", {}) == ""
