from pathlib import Path

from benchmarks.llamacpp_mtp_prompt_bench import (
    PROFILE_SPECS,
    aggregate_prompt_results,
    build_server_command,
    compare_profiles,
)


def test_build_server_command_adds_mtp_flags_only_for_mtp_profile():
    baseline = build_server_command(
        server=Path("llama-server"),
        model=Path("model.gguf"),
        host="127.0.0.1",
        port=8080,
        ctx_size=32768,
        profile=PROFILE_SPECS["baseline"],
        alias="baseline",
    )
    mtp = build_server_command(
        server=Path("llama-server"),
        model=Path("model.gguf"),
        host="127.0.0.1",
        port=8080,
        ctx_size=32768,
        profile=PROFILE_SPECS["mtp3"],
        alias="mtp3",
    )

    assert "--spec-type" not in baseline
    assert "--spec-draft-n-max" not in baseline
    assert mtp[mtp.index("--spec-type") + 1] == "mtp"
    assert mtp[mtp.index("--spec-draft-n-max") + 1] == "3"
    assert mtp[mtp.index("--model") + 1] == "model.gguf"
    assert mtp[mtp.index("--flash-attn") + 1] == "on"
    assert mtp[mtp.index("--chat-template-kwargs") + 1] == '{"preserve_thinking": true}'


def test_aggregate_prompt_results_includes_acceptance_and_wall_clock_rate():
    aggregate = aggregate_prompt_results(
        [
            {
                "ok": True,
                "predicted_n": 100,
                "predicted_per_second": 20.0,
                "draft_n": 80,
                "draft_n_accepted": 60,
                "wall_s": 5.0,
            },
            {
                "ok": True,
                "predicted_n": 50,
                "predicted_per_second": 10.0,
                "draft_n": 20,
                "draft_n_accepted": 15,
                "wall_s": 5.0,
            },
        ]
    )

    assert aggregate == {
        "n_requests": 2,
        "total_predicted": 150,
        "total_draft": 100,
        "total_draft_accepted": 75,
        "aggregate_accept_rate": 0.75,
        "wall_s_total": 10.0,
        "average_predicted_per_second": 15.0,
    }


def test_compare_profiles_reports_speedup_against_baseline():
    comparisons = compare_profiles(
        [
            {"profile": "baseline", "aggregate": {"wall_s_total": 100.0}},
            {
                "profile": "mtp3",
                "aggregate": {
                    "wall_s_total": 40.0,
                    "aggregate_accept_rate": 0.72,
                    "total_draft": 1000,
                    "total_draft_accepted": 720,
                },
            },
        ]
    )

    assert comparisons == [
        {
            "profile": "mtp3",
            "speedup_vs_baseline": 2.5,
            "aggregate_accept_rate": 0.72,
            "wall_s_total": 40.0,
            "baseline_wall_s_total": 100.0,
            "total_draft": 1000,
            "total_draft_accepted": 720,
        }
    ]
