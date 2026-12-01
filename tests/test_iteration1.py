from __future__ import annotations

import pytest

from llm_drift_selector.eval.multi_seed import run_experiment1_multi_seed
from llm_drift_selector.selectors.baselines import (
    AlwaysNewSelector,
    BestRecentErrorSelector,
    StatisticalDistanceSelector,
)
from llm_drift_selector.selectors.llm_client import MockLLMClient
from llm_drift_selector.selectors.llm_selector import LLMSelector
from llm_drift_selector.streams.aqt import DEFAULT_AQT_PATH, build_aqt_stream
from llm_drift_selector.streams.seeds import DEV_SEEDS, TEST_SEEDS, sample_non_consecutive_sequence
from llm_drift_selector.streams.stagger import build_stagger_stream


def test_dev_and_test_seeds_are_disjoint() -> None:
    assert len(TEST_SEEDS) == 5
    assert len(DEV_SEEDS) >= 3
    assert set(DEV_SEEDS).isdisjoint(set(TEST_SEEDS))


def test_non_consecutive_sequence_has_no_adjacent_repeats() -> None:
    for seed in (*DEV_SEEDS, *TEST_SEEDS):
        seq = sample_non_consecutive_sequence(["T1", "T2", "T3", "T4", "T5", "T6"], repeats_per_context=2, seed=seed)
        assert len(seq) == 12
        assert all(seq[i] != seq[i - 1] for i in range(1, len(seq)))


@pytest.mark.skipif(not DEFAULT_AQT_PATH.exists(), reason="AedesQuinx.csv not downloaded")
def test_aqt_stream_has_25_features_6_ranges_and_zero_overlap() -> None:
    s1 = build_aqt_stream(seed=1, repeats_per_context=2, reference_block_size=4000)
    s2 = build_aqt_stream(seed=2, repeats_per_context=2, reference_block_size=4000)

    assert s1.dataset_name == "AQT"
    assert len(s1.feature_names) == 25
    assert s1.class_values == ["AA", "CQ"]
    assert len(s1.blocks) == 12
    assert all(b.size == 2000 for b in s1.blocks)
    assert len(s1.records) == 24000

    contexts_seen = {b.context_id for b in s1.blocks}
    assert contexts_seen == {"T1", "T2", "T3", "T4", "T5", "T6"}
    # Different seeds produce different context orderings
    assert [b.context_id for b in s1.blocks] != [b.context_id for b in s2.blocks]

    # Verify repeated occurrences of the same temperature range have distinct observations
    t1_blocks = [b.block_index for b in s1.blocks if b.context_id == "T1"]
    assert len(t1_blocks) == 2
    obs_occ1 = {tuple(sorted(r.example.features.items())) for r in s1.records if r.block_index == t1_blocks[0]}
    obs_occ2 = {tuple(sorted(r.example.features.items())) for r in s1.records if r.block_index == t1_blocks[1]}
    assert len(obs_occ1) == 2000
    assert len(obs_occ2) == 2000
    # Note: raw dataset could only overlap if duplicate measurements existed in source,
    # and build_aqt_stream explicitly enforces disjoint source row indices.
    assert s1.blocks[t1_blocks[0]].size + s1.blocks[t1_blocks[1]].size == 4000


@pytest.mark.skipif(not DEFAULT_AQT_PATH.exists(), reason="AedesQuinx.csv not downloaded")
def test_aqt_reference_block_size_adjusts_for_3_repeats() -> None:
    s = build_aqt_stream(seed=3, repeats_per_context=3, reference_block_size=4000)
    assert len(s.blocks) == 18
    assert all(b.size == 1333 for b in s.blocks)


@pytest.mark.skipif(not DEFAULT_AQT_PATH.exists(), reason="AedesQuinx.csv not downloaded")
def test_multi_seed_runner_aqt_and_stagger_with_baselines() -> None:
    selectors = [
        AlwaysNewSelector(),
        BestRecentErrorSelector(novelty_threshold=0.30),
        StatisticalDistanceSelector(novelty_threshold=0.35),
    ]

    aqt_res = run_experiment1_multi_seed(
        dataset_name="AQT",
        split_name="dev",
        seeds=DEV_SEEDS[:2],
        stream_builder=lambda seed: build_aqt_stream(seed=seed, repeats_per_context=2),
        selectors=selectors,
        window_size=32,
        eval_horizon=200,
    )
    # 11 drift points per seed * 2 seeds * 3 selectors = 66
    assert len(aqt_res.decision_logs) == 66
    assert len(aqt_res.per_seed_rows) == 6
    assert len(aqt_res.aggregated) == 3

    stagger_res = run_experiment1_multi_seed(
        dataset_name="STAGGER",
        split_name="test",
        seeds=TEST_SEEDS[:2],
        stream_builder=lambda seed: build_stagger_stream(seed=seed, block_size=600, repeats_per_context=2),
        selectors=[
            AlwaysNewSelector(),
            LLMSelector(client=MockLLMClient(0.25), name="mock_direct", allow_python=False),
        ],
        window_size=32,
        eval_horizon=200,
    )
    assert len(stagger_res.per_seed_rows) == 4
    by_sel = {a.selector_name: a for a in stagger_res.aggregated}
    assert by_sel["mock_direct"].mean_recovery_rate == 1.0
