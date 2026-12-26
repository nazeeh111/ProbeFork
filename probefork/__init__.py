"""ProbeFork — choose a measurement, then show what the evidence permits."""

from .acquisition import Utility, UtilityPlanner
from .repeated import CanonicalPlanner
from .batches import BatchDecoder, BatchMargins
from .binding import BatchCells, BindingSelector, batch_cells, batch_openings
from .blind import BlindEpisode, BlindObservation, alias_pair, blind_action
from .calibration import (
    CalibrationEpisode,
    CalibrationObservation,
    CalibrationValue,
    calibration_channel,
    calibration_guess,
    calibration_tests,
    calibration_value,
    optimal_calibration_policy,
)
from .certificates import check_optimum
from .core import (
    Episode,
    Observation,
    Panel,
    Report,
    Result,
    Table,
    indices,
    prove,
    verify,
)
from .clarify import clarification_panels, clarification_tables
from .coding import Clarification, LocalCode
from .completions import Completions, EnumerationLimit, completions as enumerate_supports
from .credit import Credit, priority_reward, training_credit
from .diagnostics import check_coverage, coverage, coverage_proof
from .depth import DepthChallenge
from .flags import FlagChallenge
from .retest import RetestEpisode, RetestReport, RetestValue, RetestView
from .disclosure import DisclosureDesign
from .fault import FaultEpisode, FaultObservation, FaultPlanner, prove_one, verify_one
from .feedback import (
    FeedbackEpisode,
    FeedbackObservation,
    FeedbackOracle,
    ForecastInstrument,
    feedback_action,
    feedback_value,
)
from .generate import Family, draw, generate
from .leaf import LeafRule
from .placement import Placement, generate_placement
from .handoff import Handoff
from .implicit import (
    Implicit,
    ImplicitEpisode,
    ImplicitObservation,
    ImplicitReport,
    optimal_start_policy,
    shared_start,
    start_counts,
)
from .joint import JointOracle, JointValue, SuccessSets
from .mixture import Mixture, MixturePlanner, MixtureSelector, Residual
from .objectives import LeafOracle
from .oracle import Oracle, blind_regret, joint_histogram, upgrade
from .pooled import Completion, DepthLaw, PooledEpisode, PooledObservation, PooledOracle
from .profiles import named_pair, profile_pair, seven_pair
from .reader import Witness
from .retention import PreservingRollout, Retention, check_retention
from .robust import ErrorOracle
from .rollout import Rollout
from .selector import Selector
from .short import TwoStep, short_rank
from .signal import (
    Segment,
    Signal,
    SignalEpisode,
    SignalObservation,
    SignalOracle,
    SignalValue,
    signal_action,
    signal_curve,
    signal_value,
)

from .unknown import (
    UnknownEpisode, UnknownObservation, UnknownOracle, label_groups, label_panels, label_tables,
)

__all__ = [
    "CanonicalPlanner",
    "Utility",
    "UtilityPlanner",
    "LeafRule",
    "Placement",
    "generate_placement",
    "UnknownEpisode",
    "UnknownObservation",
    "UnknownOracle",
    "label_groups",
    "label_panels",
    "label_tables",
    "Clarification",
    "LocalCode",
    "enumerate_supports",
    "Completions",
    "EnumerationLimit",
    "BatchDecoder",
    "BatchMargins",
    "clarification_panels",
    "clarification_tables",
    "BatchCells",
    "BindingSelector",
    "batch_cells",
    "batch_openings",
    "BlindEpisode",
    "BlindObservation",
    "alias_pair",
    "blind_action",
    "CalibrationEpisode",
    "CalibrationObservation",
    "CalibrationValue",
    "calibration_channel",
    "calibration_guess",
    "calibration_tests",
    "calibration_value",
    "optimal_calibration_policy",
    "Credit",
    "priority_reward",
    "training_credit",
    "check_optimum",
    "coverage",
    "coverage_proof",
    "check_coverage",
    "Witness",
    "FaultEpisode",
    "FaultObservation",
    "FaultPlanner",
    "prove_one",
    "verify_one",
    "LeafOracle",
    "ForecastInstrument",
    "FeedbackOracle",
    "Signal",
    "Segment",
    "SignalEpisode",
    "SignalObservation",
    "SignalOracle",
    "SignalValue",
    "signal_action",
    "signal_curve",
    "signal_value",
    "FeedbackObservation",
    "FeedbackEpisode",
    "DepthChallenge",
    "FlagChallenge",
    "RetestEpisode",
    "RetestReport",
    "RetestValue",
    "RetestView",
    "DisclosureDesign",
    "feedback_action",
    "feedback_value",
    "Selector",
    "Handoff",
    "TwoStep",
    "short_rank",
    "Mixture",
    "MixturePlanner",
    "MixtureSelector",
    "Residual",
    "Implicit",
    "ImplicitEpisode",
    "ImplicitObservation",
    "ImplicitReport",
    "optimal_start_policy",
    "shared_start",
    "start_counts",
    "Rollout",
    "JointOracle",
    "JointValue",
    "SuccessSets",
    "Completion",
    "DepthLaw",
    "PooledEpisode",
    "PooledObservation",
    "PooledOracle",
    "named_pair",
    "seven_pair",
    "profile_pair",
    "Retention",
    "PreservingRollout",
    "check_retention",
    "ErrorOracle",
    "Episode",
    "Observation",
    "Panel",
    "Report",
    "Result",
    "Table",
    "indices",
    "prove",
    "verify",
    "Family",
    "draw",
    "generate",
    "Oracle",
    "blind_regret",
    "joint_histogram",
    "upgrade",
]
