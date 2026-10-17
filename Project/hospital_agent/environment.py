"""Block 1 — computational representation of the emergency department.

The ``Environment`` holds entities (patients, doctors, nurses, beds, rooms, equipment), their
properties, relations (assignments) and dynamic state.  ``to_facts`` converts the current state into
the symbolic facts of the Knowledge Base; ``from_dict``/``to_dict`` is the structured (JSON) input
interface; mutators (``add_patient``, ``set_operational`` …) implement the dynamic changes.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .logic import A, Atom

VITAL_KEYS = ("hr", "sbp", "spo2", "rr", "temp")

# Perception thresholds turning numbers into the qualitative predicates used by the rules.
LOW_SBP, LOW_SPO2, VERY_LOW_SPO2 = 100, 92, 90
HIGH_HR, FEVER, TACHYPNEA, ELDERLY = 110, 38.0, 24, 65

# Which specialist a symptom calls for.  A patient with no symptom listed here needs a General doctor.
SYMPTOM_SPECIALTY = {
    "ChestPain": "Cardiology",
    "Palpitations": "Cardiology",
    "Stroke": "Neurology",
    "Seizure": "Neurology",
}
KNOWN_SYMPTOMS = ["ChestPain", "ShortnessOfBreath", "AbdominalPain", "Fever", "Headache", "AlteredConsciousness",
                  "Palpitations", "Dizziness", "Vomiting", "Trauma", "Stroke", "Seizure"]


@dataclass
class Patient:
    id: str
    age: int
    hr: float
    spo2: float
    temp: float
    sbp: Optional[float] = None          # systolic pressure (mmHg); optional if ``bp`` category is given
    bp: Optional[str] = None             # "Low" | "Normal" | "High" (derived from sbp when absent)
    rr: float = 16
    symptoms: List[str] = field(default_factory=list)
    history: List[Dict[str, float]] = field(default_factory=list)  # time-ordered vitals readings (oldest first)
    # --- dynamic care state
    doctor: Optional[str] = None
    nurse: Optional[str] = None
    bed: Optional[str] = None            # reserved (not yet in_bed) or occupied bed/room
    in_bed: bool = False
    evaluated: bool = False
    urgently_evaluated: bool = False
    monitored: bool = False
    reevaluated: bool = False
    vitals_version: int = 0              # incremented whenever vitals change -> triggers re-prediction

    def __post_init__(self) -> None:
        if self.sbp is None and self.bp is None:
            raise ValueError(f"{self.id}: give either sbp or bp")
        if self.bp is None:
            self.bp = "Low" if self.sbp < LOW_SBP else ("High" if self.sbp >= 160 else "Normal")
        if self.sbp is None:  # representative value for the category (used only by the ML features)
            self.sbp = {"Low": 88.0, "Normal": 120.0, "High": 170.0}[self.bp]

    @property
    def waiting(self) -> bool:
        return not self.in_bed

    @property
    def committed(self) -> bool:
        """Patient already moved into a bed: its allocation is no longer revisable."""
        return self.in_bed

    def vitals(self) -> Dict[str, float]:
        return dict(hr=self.hr, sbp=self.sbp, spo2=self.spo2, rr=self.rr, temp=self.temp)

    def readings(self) -> List[Dict[str, float]]:
        """History followed by the current reading; missing channels are filled with the current values."""
        cur = self.vitals()
        rows = [{k: float(r.get(k, cur[k])) for k in VITAL_KEYS} for r in self.history]
        if not rows or any(rows[-1][k] != cur[k] for k in VITAL_KEYS):
            rows.append({k: float(cur[k]) for k in VITAL_KEYS})
        return rows

    def clear_care(self) -> None:
        self.doctor = self.nurse = self.bed = None
        self.in_bed = self.monitored = self.reevaluated = False
        # the clinical evaluation really happened, so evaluated/urgently_evaluated persist


@dataclass
class Resource:
    id: str
    kind: str                 # doctor | nurse | bed | equipment
    subtype: str              # specialty / ICU|ER|EXAM / Monitor
    operational: bool = True
    holder: Optional[str] = None   # patient id currently holding the resource
    location: Optional[str] = None  # equipment -> bed id

    @property
    def available(self) -> bool:
        return self.operational and self.holder is None


class Environment:
    def __init__(self) -> None:
        self.patients: Dict[str, Patient] = {}
        self.resources: Dict[str, Resource] = {}
        self.version = 0          # incremented at every external change
        self.log: List[str] = []

    # ------------------------------------------------------------------ construction / interface
    @classmethod
    def from_dict(cls, spec: Dict[str, Any]) -> "Environment":
        env = cls()
        res = spec.get("resources", {})
        for d in res.get("doctors", []):
            env.add_resource(Resource(d["id"], "doctor", d["specialty"], d.get("operational", True)))
        for n in res.get("nurses", []):
            env.add_resource(Resource(n["id"], "nurse", "Nurse", n.get("operational", True)))
        for b in res.get("beds", []):
            env.add_resource(Resource(b["id"], "bed", b["type"], b.get("operational", True)))
        for e in res.get("equipment", []):
            env.add_resource(Resource(e["id"], "equipment", e.get("type", "Monitor"), location=e.get("location")))
        for p in spec.get("patients", []):
            env.add_patient(p)
        env.version = 0
        env.log.clear()
        return env

    def to_dict(self) -> Dict[str, Any]:
        r = self.resources.values()
        return {
            "resources": {
                "doctors": [{"id": x.id, "specialty": x.subtype} for x in r if x.kind == "doctor"],
                "nurses": [{"id": x.id} for x in r if x.kind == "nurse"],
                "beds": [{"id": x.id, "type": x.subtype} for x in r if x.kind == "bed"],
                "equipment": [{"id": x.id, "type": x.subtype, "location": x.location} for x in r if x.kind == "equipment"],
            },
            "patients": [
                {k: v for k, v in p.__dict__.items() if k in ("id", "age", "hr", "sbp", "bp", "spo2", "temp", "rr", "symptoms", "history")}
                for p in self.patients.values()
            ],
        }

    def add_resource(self, r: Resource) -> None:
        self.resources[r.id] = r

    def add_patient(self, spec: Dict[str, Any] | Patient) -> Patient:
        p = spec if isinstance(spec, Patient) else Patient(**{k: v for k, v in spec.items() if k in Patient.__dataclass_fields__})
        if p.id in self.patients:
            raise ValueError(f"patient {p.id} already exists")
        for s in p.symptoms:
            if s not in KNOWN_SYMPTOMS:
                self.log.append(f"note: unknown symptom {s!r} for {p.id}; it will be handled by a General doctor")
        self.patients[p.id] = p
        self.version += 1
        self.log.append(f"patient {p.id} arrived")
        return p

    def update_vitals(self, pid: str, **vitals: float) -> None:
        p = self.patients[pid]
        p.history = p.readings()  # current reading becomes history
        for k, v in vitals.items():
            if k == "bp":
                p.bp = v
            elif k in VITAL_KEYS:
                setattr(p, k, float(v))
            else:
                raise ValueError(f"unknown vital {k}")
        if "sbp" in vitals and "bp" not in vitals:
            p.bp = "Low" if p.sbp < LOW_SBP else ("High" if p.sbp >= 160 else "Normal")
        p.vitals_version += 1
        self.version += 1
        self.log.append(f"vitals of {pid} updated: {vitals}")

    def set_operational(self, rid: str, ok: bool) -> None:
        r = self.resources[rid]
        r.operational = ok
        self.version += 1
        self.log.append(f"resource {rid} {'back in service' if ok else 'became UNAVAILABLE'}")
        if not ok and r.holder:
            p = self.patients[r.holder]
            self.log.append(f"  -> reservation/occupation of {rid} by {p.id} is lost")
            self.release_patient(p.id)

    # ------------------------------------------------------------------ state updates
    def release_patient(self, pid: str) -> None:
        """Free every resource held by a patient and put it back in the waiting queue."""
        p = self.patients[pid]
        for r in self.resources.values():
            if r.holder == pid:
                r.holder = None
        p.clear_care()

    def release_uncommitted(self) -> List[str]:
        """Cancel the reservations of all patients not yet moved into a bed (they are revisable)."""
        released = []
        for p in self.patients.values():
            if not p.in_bed and (p.doctor or p.nurse or p.bed):
                self.release_patient(p.id)
                released.append(p.id)
        return released

    def revisable_patients(self) -> List[Patient]:
        return [p for p in self.patients.values() if not p.in_bed]

    def free(self, kind: str, subtype: Optional[str] = None) -> List[Resource]:
        return [r for r in self.resources.values() if r.kind == kind and r.available and (subtype is None or r.subtype == subtype)]

    def has_monitor(self, bed_id: str) -> bool:
        return any(r.kind == "equipment" and r.subtype == "Monitor" and r.location == bed_id and r.operational
                   for r in self.resources.values())

    def copy(self) -> "Environment":
        return copy.deepcopy(self)

    # ------------------------------------------------------------------ symbolic view
    def to_facts(self) -> List[Atom]:
        """Perception: translate the current state into ground facts for the Knowledge Base."""
        F: List[Atom] = []
        specialties = set()
        for p in self.patients.values():
            P = p.id
            F += [A("Patient", P), A("Age", P, int(p.age)), A("HeartRate", P, p.hr), A("SystolicBP", P, p.sbp),
                  A("OxygenSaturation", P, p.spo2), A("Temperature", P, p.temp), A("RespiratoryRate", P, p.rr)]
            if p.bp == "Low":
                F.append(A("LowBloodPressure", P))
            if p.spo2 < LOW_SPO2:
                F.append(A("LowOxygen", P))
            if p.spo2 < VERY_LOW_SPO2:
                F.append(A("VeryLowOxygen", P))
            if p.hr > HIGH_HR:
                F.append(A("HighHeartRate", P))
            if p.temp >= FEVER:
                F.append(A("Fever", P))
            if p.rr >= TACHYPNEA:
                F.append(A("Tachypnea", P))
            if p.age >= ELDERLY:
                F.append(A("Elderly", P))
            for s in p.symptoms:
                F.append(A("HasSymptom", P, s))
                if s in SYMPTOM_SPECIALTY:
                    F.append(A("SpecialistFor", s, SYMPTOM_SPECIALTY[s]))
            if not any(s in SYMPTOM_SPECIALTY for s in p.symptoms):  # perception-level closed world
                F.append(A("GeneralComplaint", P))
            F.append(A("PatientWaiting", P) if p.waiting else A("UnderTreatment", P))
            if p.doctor:
                F.append(A("DoctorAssigned", P, p.doctor))
            if p.nurse:
                F.append(A("NurseAssigned", P, p.nurse))
            if p.bed:
                F.append(A("Reserved", P, p.bed))
            if p.in_bed:
                F.append(A("InBed", P, p.bed))
            if p.evaluated:
                F.append(A("Evaluated", P))
            if p.urgently_evaluated:
                F.append(A("UrgentlyEvaluated", P))
            if p.monitored:
                F.append(A("Monitored", P))
            if p.reevaluated:
                F.append(A("Reevaluated", P))
        for r in self.resources.values():
            F.append(A({"doctor": "Doctor", "nurse": "Nurse", "bed": "Bed", "equipment": "Equipment"}[r.kind], r.id))
            if r.kind == "doctor":
                F.append(A("Specialty", r.id, r.subtype))
                specialties.add(r.subtype)
            elif r.kind == "bed":
                F.append(A("Type", r.id, r.subtype))
                if self.has_monitor(r.id):
                    F.append(A("HasMonitor", r.id))
            elif r.kind == "equipment":
                F += [A("EquipmentType", r.id, r.subtype)] + ([A("LocatedAt", r.id, r.location)] if r.location else [])
            if r.available:
                F.append(A("Available", r.id))
            elif not r.operational:
                F.append(A("OutOfService", r.id))
        for sp in specialties:  # any specialist can cover a General need
            F.append(A("CanCover", sp, "General"))
        return F

    def summary(self) -> str:
        lines = ["  Patients:"]
        for p in self.patients.values():
            where = f"in {p.bed}" if p.in_bed else (f"reserved {p.bed}" if p.bed else "waiting")
            staff = ",".join(x for x in (p.doctor, p.nurse) if x) or "-"
            lines.append(f"    {p.id}: age {p.age}, HR {p.hr:g}, SBP {p.sbp:g} ({p.bp}), SpO2 {p.spo2:g}, T {p.temp:g}, RR {p.rr:g}, "
                         f"{'/'.join(p.symptoms) or 'no symptoms'} | {where} | staff {staff}")
        lines.append("  Resources:")
        for r in self.resources.values():
            st = "OUT OF SERVICE" if not r.operational else (f"held by {r.holder}" if r.holder else "available")
            lines.append(f"    {r.id:<6} {r.kind}/{r.subtype:<10} {st}")
        return "\n".join(lines)
