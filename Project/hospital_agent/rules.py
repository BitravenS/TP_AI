"""The agent's symbolic domain knowledge (Block 2): Horn rules over the facts produced by perception,
Machine Learning (``ML_Risk``) and Deep Learning (``DL_Risk``)."""
from __future__ import annotations

from .logic import Rule, parse_rule

# Confidence thresholds used to accept learned evidence into the reasoning.
T_CRITICAL, T_HIGH, T_LOW = 0.8, 0.6, 0.5

RULE_TEXTS = [
    # --- explicit clinical-style knowledge (educational, not real medical advice)
    ("R1_chestpain_lowbp", "HasSymptom(x,ChestPain) AND LowBloodPressure(x) -> HighRisk(x)"),
    ("R2_hypoxia_dyspnea", "LowOxygen(x) AND HasSymptom(x,ShortnessOfBreath) -> HighRisk(x)"),
    ("R3_altered_consc", "HasSymptom(x,AlteredConsciousness) AND LowBloodPressure(x) -> HighRisk(x)"),
    ("R4_high_urgent", "HighRisk(x) -> RequiresUrgentEvaluation(x)"),
    # --- evidence from learning components
    ("R5_dl_critical", f"DL_Risk(x,Critical,p) AND GE(p,{T_CRITICAL}) -> CriticalRisk(x)"),
    ("R6_ml_critical", f"ML_Risk(x,Critical,p) AND GE(p,{T_CRITICAL}) -> CriticalRisk(x)"),
    ("R7_ml_high", f"ML_Risk(x,High,p) AND GE(p,{T_HIGH}) -> MLHighRisk(x)"),
    ("R8_dl_high", f"DL_Risk(x,High,p) AND GE(p,{T_HIGH}) -> MLHighRisk(x)"),
    ("R9_ml_symptom", "MLHighRisk(x) AND HasSymptom(x,ChestPain) -> RequiresUrgentEvaluation(x)"),
    ("R10_mlhigh_urgent", "MLHighRisk(x) -> HighRisk(x)"),
    ("R11_corroborated", "HighRisk(x) AND MLHighRisk(x) AND VeryLowOxygen(x) -> CriticalRisk(x)"),
    ("R12_ml_medium", f"ML_Risk(x,Medium,p) AND GE(p,{T_LOW}) -> MediumRisk(x)"),
    ("R13_ml_low", f"ML_Risk(x,Low,p) AND GE(p,{T_LOW}) -> LowRisk(x)"),
    # --- derived requirements handed to Search
    ("R14_critical_icu", "CriticalRisk(x) -> RequiresICU(x)"),
    ("R15_critical_urgent", "CriticalRisk(x) -> RequiresUrgentEvaluation(x)"),
    ("R16_icu_nurse", "RequiresICU(x) -> RequiresNurse(x)"),
    ("R17_icu_doctor", "RequiresICU(x) -> RequiresDoctor(x)"),
    ("R18_high_bed", "HighRisk(x) -> RequiresEmergencyBed(x)"),
    ("R19_medium_bed", "MediumRisk(x) -> RequiresEmergencyBed(x)"),
    ("R20_bed_doctor", "RequiresEmergencyBed(x) -> RequiresDoctor(x)"),
    ("R21_low_room", "LowRisk(x) -> RequiresExamRoom(x)"),
    ("R22_low_nurse", "RequiresExamRoom(x) -> RequiresNurse(x)"),
    ("R23_critical_prio", "CriticalRisk(x) -> Priority(x,Critical)"),
    ("R24_high_prio", "HighRisk(x) -> Priority(x,High)"),
    ("R25_medium_prio", "MediumRisk(x) -> Priority(x,Medium)"),
    ("R26_low_prio", "LowRisk(x) -> Priority(x,Low)"),
    # --- staffing knowledge
    ("R27_specialist_need", "HasSymptom(x,s) AND SpecialistFor(s,t) -> RequiresSpecialist(x,t)"),
    ("R27b_general_need", "GeneralComplaint(x) -> RequiresSpecialist(x,General)"),
    ("R28_qualified", "RequiresSpecialist(x,t) AND Specialty(d,t) -> Qualified(d,x)"),
    ("R30_generalist_cover", "RequiresSpecialist(x,t) AND Specialty(d,General) -> CoverAvailable(d,x)"),
    ("R29_qualified_cover", "RequiresSpecialist(x,t) AND CanCover(u,t) AND Specialty(d,u) -> Qualified(d,x)"),
]


def default_rules() -> list[Rule]:
    return [parse_rule(n, t) for n, t in RULE_TEXTS]
