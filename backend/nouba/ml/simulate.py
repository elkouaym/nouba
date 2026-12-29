"""A fictional regional hospital ("CHR Atlas", demo) and two years of its
outpatient consultations.

Nothing here comes from real patients. The generator encodes, in a hidden
"true" model, the determinants that the literature most often associates with
missed appointments (Dantas et al., 2018: long lead time, previous no-shows,
distance, younger adults, lower socioeconomic status) plus effects the
application cannot see (a latent reliability per patient, daily shocks). The
application only receives what a hospital information system would hold; the
true probabilities are written to the separate `sim` schema so the model can be
compared with the best possible prediction.
"""

from __future__ import annotations

import bisect
import math
import random
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Africa/Casablanca")


@dataclass(frozen=True, slots=True)
class SpecialtySpec:
    id: int
    code: str
    name_fr: str
    name_ar: str
    slot_minutes: int
    capacity: int
    effect: float            # hidden effect on the no-show logit
    follow_up_share: float   # probability that an attended visit leads to a follow-up
    first_lead: float        # median desired lead time for a first visit (days)
    age_range: tuple[int, int]


SPECIALTIES: tuple[SpecialtySpec, ...] = (
    SpecialtySpec(1, "CAR", "Cardiologie", "أمراض القلب", 15, 14, -0.15, 0.70, 75, (40, 88)),
    SpecialtySpec(2, "END", "Endocrinologie", "الغدد والسكري", 20, 12, -0.05, 0.75, 60, (25, 82)),
    SpecialtySpec(3, "OPH", "Ophtalmologie", "طب العيون", 12, 16, 0.10, 0.45, 90, (8, 88)),
    SpecialtySpec(4, "DER", "Dermatologie", "الأمراض الجلدية", 15, 14, 0.35, 0.40, 55, (12, 75)),
    SpecialtySpec(5, "PED", "Pédiatrie", "طب الأطفال", 15, 14, -0.10, 0.50, 35, (0, 15)),
    SpecialtySpec(6, "TRA", "Traumatologie-orthopédie", "جراحة العظام والمفاصل", 15, 14, 0.15, 0.55, 50, (15, 85)),
)

# Two doctors per specialty, three half-days each: (weekday, "AM"/"PM").
DOCTORS: tuple[tuple[int, int, str, tuple[tuple[int, str], ...]], ...] = (
    (1, 1, "Dr Nadia Amrani", ((0, "AM"), (2, "AM"), (3, "PM"))),
    (2, 1, "Dr Youssef Tahiri", ((1, "AM"), (3, "AM"), (4, "AM"))),
    (3, 2, "Dr Salma Idrissi", ((0, "AM"), (1, "PM"), (3, "AM"))),
    (4, 2, "Dr Hicham Berrada", ((2, "AM"), (2, "PM"), (4, "AM"))),
    (5, 3, "Dr Leila Ouazzani", ((0, "AM"), (1, "AM"), (4, "PM"))),
    (6, 3, "Dr Omar Chraibi", ((2, "AM"), (3, "AM"), (3, "PM"))),
    (7, 4, "Dr Ghita Benjelloun", ((1, "AM"), (2, "PM"), (4, "AM"))),
    (8, 4, "Dr Mehdi Alaoui", ((0, "PM"), (3, "AM"), (4, "PM"))),
    (9, 5, "Dr Asmae Lahlou", ((0, "AM"), (2, "AM"), (4, "AM"))),
    (10, 5, "Dr Rachid Naciri", ((1, "AM"), (1, "PM"), (3, "AM"))),
    (11, 6, "Dr Karima Sebti", ((0, "AM"), (2, "PM"), (3, "AM"))),
    (12, 6, "Dr Anas Filali", ((1, "AM"), (4, "AM"), (4, "PM"))),
)

FIXED_HOLIDAYS = {(1, 1), (1, 11), (1, 14), (5, 1), (7, 30), (8, 14), (8, 20), (8, 21), (11, 6), (11, 18)}
# Religious holidays move with the lunar calendar; these dates are approximate
# and only used to make the fictional calendar plausible.
LUNAR_HOLIDAYS = {
    date(2025, 3, 31), date(2025, 4, 1), date(2025, 6, 7), date(2025, 6, 8), date(2025, 6, 27),
    date(2025, 9, 5), date(2025, 9, 6), date(2026, 3, 20), date(2026, 3, 21), date(2026, 5, 27),
    date(2026, 5, 28), date(2026, 6, 16), date(2026, 8, 25), date(2026, 8, 26), date(2027, 3, 10),
    date(2027, 3, 11), date(2027, 5, 17), date(2027, 5, 18),
}
RAMADAN = (
    (date(2025, 3, 1), date(2025, 3, 30)),
    (date(2026, 2, 18), date(2026, 3, 19)),
    (date(2027, 2, 8), date(2027, 3, 9)),
)

FIRST_F = ["Fatima", "Khadija", "Aicha", "Meryem", "Salma", "Hajar", "Imane", "Nawal", "Zineb", "Samira",
           "Hanane", "Malika", "Rachida", "Siham", "Kawtar", "Asmae", "Hind", "Loubna", "Naima", "Ikram",
           "Yasmine", "Rim", "Souad", "Btissam", "Houda", "Latifa", "Ghizlane", "Najat", "Wafae", "Sanae"]
FIRST_M = ["Mohamed", "Ahmed", "Youssef", "Hamza", "Omar", "Ayoub", "Mehdi", "Rachid", "Said", "Karim",
           "Hassan", "Abdellah", "Mustapha", "Ilyas", "Anas", "Amine", "Brahim", "Driss", "Hicham", "Khalid",
           "Adil", "Soufiane", "Yassine", "Nabil", "Ismail", "Abdelaziz", "Jamal", "Tarik", "Zakaria", "Reda"]
LAST = ["Alami", "Benali", "Chakir", "Daoudi", "El Fassi", "Ghazi", "Haddad", "Idrissi", "Jabri", "Kabbaj",
        "Lamrani", "Mansouri", "Naciri", "Ouali", "Rahali", "Saidi", "Tazi", "Wahbi", "Yacoubi", "Zerouali",
        "Amraoui", "Bennani", "Cherkaoui", "Dahbi", "Ennaji", "Fikri", "Guessous", "Hilali", "Kadiri", "Lahrichi",
        "Moussaoui", "Nejjar", "Ouazzani", "Rifai", "Skalli", "Touimi", "Zniber", "Bakkali", "Chraibi", "Bouzid"]
# (name, milieu, min km, max km). Fictional localities around the fictional hospital.
LOCALITIES = [
    ("Centre-ville", "urbain", 0.8, 4.5), ("Hay Nour", "urbain", 2.0, 6.0), ("Hay Al Wifaq", "urbain", 3.0, 8.0),
    ("Quartier des Orangers", "urbain", 4.0, 9.0), ("Hay Essalam", "urbain", 5.0, 12.0),
    ("Cité Annasr", "urbain", 8.0, 16.0), ("Sidi Bouzekri (périphérie)", "urbain", 12.0, 22.0),
    ("Douar Lamhara", "rural", 22.0, 35.0), ("Douar Tighza", "rural", 28.0, 46.0),
    ("Commune Aït Oumghar", "rural", 35.0, 60.0), ("Douar Bni Yakhlef", "rural", 45.0, 75.0),
    ("Commune Tamazirt", "rural", 60.0, 110.0),
]
LOCALITY_WEIGHTS = [10, 12, 12, 10, 10, 9, 8, 7, 7, 6, 5, 4]


def distance_band(km: float) -> int:
    return 0 if km < 5 else 1 if km < 20 else 2 if km < 50 else 3


def is_ramadan(d: date) -> bool:
    return any(a <= d <= b for a, b in RAMADAN)


def is_winter(d: date) -> bool:
    return d.month in (11, 12, 1, 2)


def is_working_day(d: date) -> bool:
    return d.weekday() < 5 and (d.month, d.day) not in FIXED_HOLIDAYS and d not in LUNAR_HOLIDAYS


def age_band(age: int) -> str:
    return "0-17" if age < 18 else "18-34" if age < 35 else "35-59" if age < 60 else "60+"


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


INTERCEPT = -2.9
DIST_EFFECT = {0: -0.25, 1: 0.0, 2: 0.30, 3: 0.55}
WEEKDAY_EFFECT = {0: 0.10, 1: 0.0, 2: 0.0, 3: 0.05, 4: 0.25}
AGE_EFFECT = {"0-17": 0.05, "18-34": 0.35, "35-59": 0.0, "60+": -0.20}
CONF_EFFECT = {"none": 0.0, "sms_sent": 0.25, "confirmed": -1.0}


def true_logit(*, lead_days: int, hist_rate: float, first: bool, band: int, weekday: int, pm: bool,
               spec_effect: float, age_b: str, tadamon: bool, latent: float, ramadan: bool,
               winter: bool, day_shock: float, confirmation: str) -> float:
    z = INTERCEPT
    z += 0.38 * math.log1p(lead_days / 7.0)
    z += 2.0 * (hist_rate - 0.22)
    z += 0.30 * first
    z += DIST_EFFECT[band]
    z += WEEKDAY_EFFECT[weekday]
    z += 0.20 * pm
    z += spec_effect
    z += AGE_EFFECT[age_b]
    z += 0.25 * tadamon
    z += latent
    z += 0.30 * (ramadan and pm)
    z += 0.35 * (winter and band >= 2)
    z += day_shock
    z += CONF_EFFECT[confirmation]
    return z


@dataclass(slots=True)
class Patient:
    id: str
    file_number: str
    first_name: str
    last_name: str
    phone: str
    birth_year: int
    sex: str
    insurance: str
    commune: str
    milieu: str
    distance_km: float
    language: str
    latent: float
    history: list[bool] = field(default_factory=list)  # True = no-show, in date order

    @property
    def band(self) -> int:
        return distance_band(self.distance_km)

    def hist_rate(self) -> float:
        n = len(self.history)
        return (sum(self.history) + 0.22 * 2) / (n + 2)


@dataclass(slots=True)
class Session:
    id: int
    specialty: SpecialtySpec
    doctor_id: int
    starts_at: datetime   # aware, UTC
    local_day: date
    pm: bool
    room: str
    capacity: int
    taken: list[bool]


@dataclass(slots=True)
class Appointment:
    id: int
    session: Session
    slot_index: int
    patient: Patient
    kind: str
    booked_at: datetime
    status: str = "booked"
    confirmation: str = "none"
    cancelled_at: datetime | None = None
    cancel_reason: str | None = None
    attendance_at: datetime | None = None
    p_true: float | None = None


@dataclass(slots=True)
class World:
    today: date
    patients: list[Patient]
    sessions: list[Session]
    appointments: list[Appointment]
    waitlist: list[dict]
    pilot_start: date
    meta: dict


def _local_dt(d: date, hh: int, mm: int) -> datetime:
    return datetime.combine(d, time(hh, mm), tzinfo=TZ).astimezone(UTC)


class _Generator:
    def __init__(self, today: date, seed: int) -> None:
        self.today = today
        self.rng = random.Random(seed)
        self.start = today - timedelta(days=760)
        self.end = today + timedelta(days=150)
        self.pilot_start = today - timedelta(days=150)
        self.patients: list[Patient] = []
        self.sessions_by_spec: dict[int, list[Session]] = defaultdict(list)
        self.session_days: dict[int, list[date]] = defaultdict(list)
        self.appointments: list[Appointment] = []
        self.by_day: dict[date, list[Appointment]] = defaultdict(list)
        self.day_shock: dict[date, float] = {}
        self.phones: set[str] = set()
        self.file_seq = 0

    # -- people -----------------------------------------------------------
    def new_patient(self, spec: SpecialtySpec) -> Patient:
        rng = self.rng
        sex = "F" if rng.random() < (0.56 if spec.code in ("END", "DER") else 0.5) else "M"
        lo, hi = spec.age_range
        age = int(rng.triangular(lo, hi, (lo + hi) * 0.55))
        name, milieu, kmin, kmax = rng.choices(LOCALITIES, weights=LOCALITY_WEIGHTS)[0]
        km = round(rng.uniform(kmin, kmax), 1)
        u = rng.random()
        insurance = "amo_tadamon" if u < (0.48 if milieu == "rural" else 0.30) else (
            "amo_salarie" if u < 0.78 else "amo_tns")
        while True:
            phone = f"06 00 {rng.randint(0, 99):02d} {rng.randint(0, 99):02d} {rng.randint(0, 99):02d}"
            if phone not in self.phones:
                self.phones.add(phone)
                break
        self.file_seq += 1
        p = Patient(
            id=str(uuid.UUID(int=rng.getrandbits(128), version=4)),
            file_number=f"AT-{self.today.year - (1 if self.file_seq % 3 else 2)}-{self.file_seq:06d}",
            first_name=rng.choice(FIRST_F if sex == "F" else FIRST_M),
            last_name=rng.choice(LAST),
            phone=phone,
            birth_year=self.today.year - age,
            sex=sex,
            insurance=insurance,
            commune=name,
            milieu=milieu,
            distance_km=km,
            language="ar" if rng.random() < (0.75 if milieu == "rural" else 0.5) else "fr",
            latent=rng.gauss(0.0, 0.55),
        )
        self.patients.append(p)
        return p

    # -- calendar -----------------------------------------------------------
    def build_sessions(self) -> None:
        sid = 0
        specs = {s.id: s for s in SPECIALTIES}
        d = self.start
        while d <= self.end:
            if is_working_day(d):
                for doc_id, spec_id, _name, pattern in DOCTORS:
                    for wd, period in pattern:
                        if d.weekday() != wd:
                            continue
                        spec = specs[spec_id]
                        pm = period == "PM"
                        ram = is_ramadan(d)
                        hh, mm = (14, 0) if pm else (8, 30)
                        if ram:
                            hh, mm = (13, 0) if pm else (9, 0)
                        cap = spec.capacity - (2 if ram else 0)
                        sid += 1
                        s = Session(sid, spec, doc_id, _local_dt(d, hh, mm), d, pm,
                                    f"Box {spec.code}-{1 + doc_id % 2}", cap, [False] * cap)
                        self.sessions_by_spec[spec_id].append(s)
            d += timedelta(days=1)
        for spec_id, lst in self.sessions_by_spec.items():
            lst.sort(key=lambda s: s.starts_at)
            self.session_days[spec_id] = [s.local_day for s in lst]

    def book(self, patient: Patient, spec: SpecialtySpec, booked_at: datetime, desired: date, kind: str) -> Appointment | None:
        days = self.session_days[spec.id]
        lst = self.sessions_by_spec[spec.id]
        i = bisect.bisect_left(days, desired)
        while i < len(lst):
            s = lst[i]
            if s.starts_at > booked_at + timedelta(hours=20):
                for k, used in enumerate(s.taken):
                    if not used:
                        s.taken[k] = True
                        a = Appointment(len(self.appointments) + 1, s, k, patient, kind, booked_at)
                        self.appointments.append(a)
                        self.by_day[s.local_day].append(a)
                        return a
            i += 1
        return None  # beyond the simulated horizon

    def booking_time(self, d: date) -> datetime:
        return _local_dt(d, self.rng.randint(8, 15), self.rng.choice((0, 10, 20, 30, 40, 50)))

    # -- main loop ----------------------------------------------------------
    def run(self) -> World:
        rng = self.rng
        self.build_sessions()
        weekly_cap = {s.id: sum(1 for _ in self.sessions_by_spec[s.id]) for s in SPECIALTIES}
        span_weeks = (self.end - self.start).days / 7
        # Initial backlog: patients already booked when the simulation starts.
        for spec in SPECIALTIES:
            per_week = weekly_cap[spec.id] / span_weeks * spec.capacity
            for _ in range(int(per_week * 9)):
                p = self.new_patient(spec)
                lead = int(rng.uniform(5, 120))
                booked = self.booking_time(self.start - timedelta(days=max(1, 120 - lead)))
                self.book(p, spec, booked, self.start + timedelta(days=lead % 110), rng.choice(("first", "follow_up")))
        d = self.start
        while d < self.today:
            self.day_shock[d] = rng.gauss(0.0, 0.12)
            if is_working_day(d):
                self.new_referrals(d, weekly_cap, span_weeks)
            self.resolve_day(d)
            d += timedelta(days=1)
        self.prepare_today()
        waitlist = self.build_waitlist()
        meta = {
            "today": self.today.isoformat(),
            "pilot_start": self.pilot_start.isoformat(),
            "intercept": INTERCEPT,
            "seed_note": "Fictional data generated by nouba.ml.simulate",
        }
        sessions = [s for lst in self.sessions_by_spec.values() for s in lst]
        return World(self.today, self.patients, sessions, self.appointments, waitlist, self.pilot_start, meta)

    def new_referrals(self, d: date, weekly_cap: dict[int, int], span_weeks: float) -> None:
        rng = self.rng
        for spec in SPECIALTIES:
            slots_per_week = weekly_cap[spec.id] / span_weeks * spec.capacity
            # 97 % load once follow-ups and re-bookings are counted.
            lam = 0.97 * slots_per_week * (1 - 0.78 * spec.follow_up_share) / 5.0
            for _ in range(_poisson(rng, lam)):
                p = self.new_patient(spec) if rng.random() > 0.12 or not self.patients else rng.choice(self.patients)
                lead = max(7, int(rng.lognormvariate(math.log(spec.first_lead), 0.45)))
                self.book(p, spec, self.booking_time(d), d + timedelta(days=lead), "first")

    def resolve_day(self, d: date) -> None:
        rng = self.rng
        for a in sorted(self.by_day.get(d, []), key=lambda a: (a.session.starts_at, a.slot_index)):
            s = a.session
            # Cancellations made in advance (historically, the slot stays empty).
            if a.status == "booked" and rng.random() < 0.045:
                delta = (s.starts_at - a.booked_at).total_seconds()
                a.status = "cancelled"
                a.cancel_reason = "patient"
                a.cancelled_at = a.booked_at + timedelta(seconds=delta * rng.uniform(0.2, 0.95))
                s.taken[a.slot_index] = False
                continue
            if a.status == "cancelled":
                continue
            p = a.patient
            # SMS pilot: reminder two days before, with reply.
            if d >= self.pilot_start:
                reply = rng.random()
                base = _sigmoid(0.9 - 1.6 * p.latent - 2.0 * (p.hist_rate() - 0.22))
                if reply < 0.06:
                    a.status, a.confirmation = "cancelled", "declined"
                    a.cancel_reason, a.cancelled_at = "patient", s.starts_at - timedelta(hours=rng.uniform(30, 50))
                    s.taken[a.slot_index] = False
                    continue
                a.confirmation = "confirmed" if rng.random() < base * 0.8 else "sms_sent"
            lead_days = max(0, (s.starts_at - a.booked_at).days)
            age = self.today.year - p.birth_year - (self.today - d).days // 365
            z = true_logit(
                lead_days=lead_days, hist_rate=p.hist_rate(), first=a.kind == "first", band=p.band,
                weekday=d.weekday(), pm=s.pm, spec_effect=s.specialty.effect, age_b=age_band(max(age, 0)),
                tadamon=p.insurance == "amo_tadamon", latent=p.latent, ramadan=is_ramadan(d),
                winter=is_winter(d), day_shock=self.day_shock[d], confirmation=a.confirmation,
            )
            a.p_true = _sigmoid(z)
            no_show = rng.random() < a.p_true
            a.status = "no_show" if no_show else "attended"
            a.attendance_at = s.starts_at + timedelta(minutes=s.specialty.slot_minutes * a.slot_index + 5)
            p.history.append(no_show)
            # Follow-ups are booked at the end of the visit; no-shows sometimes call back.
            if not no_show and rng.random() < s.specialty.follow_up_share:
                interval = int(rng.uniform(60, 180))
                self.book(p, s.specialty, a.attendance_at + timedelta(minutes=20), d + timedelta(days=interval), "follow_up")
            elif no_show and rng.random() < 0.5:
                later = d + timedelta(days=rng.randint(1, 14))
                lead = max(10, int(rng.lognormvariate(math.log(s.specialty.first_lead * 0.8), 0.4)))
                self.book(p, s.specialty, self.booking_time(later), later + timedelta(days=lead), a.kind)

    def prepare_today(self) -> None:
        """Appointments from today on are in the future: no outcome yet.

        Reminders already went out (two days ahead) for today and tomorrow; a few
        patients answered that they cannot come, which released their slot.
        """
        rng = self.rng
        horizon = self.today + timedelta(days=2)
        for a in self.appointments:
            d = a.session.local_day
            if d < self.today or a.status != "booked":
                continue
            if d < horizon:
                r = rng.random()
                if r < 0.07:
                    a.status, a.confirmation = "cancelled", "declined"
                    a.cancel_reason = "patient"
                    a.cancelled_at = datetime.combine(self.today, time(7, 40), tzinfo=TZ).astimezone(UTC) - timedelta(
                        hours=rng.uniform(1, 30))
                    a.session.taken[a.slot_index] = False
                elif r < 0.54:
                    a.confirmation = "confirmed"
                    a.status = "confirmed"
                else:
                    a.confirmation = "sms_sent"

    def build_waitlist(self) -> list[dict]:
        """Patients holding a distant appointment who asked for an earlier date."""
        rng = self.rng
        out = []
        seen: set[tuple[str, int]] = set()
        now = datetime.combine(self.today, time(8, 0), tzinfo=TZ).astimezone(UTC)
        for a in self.appointments:
            s = a.session
            if s.local_day < self.today + timedelta(days=21) or a.status not in ("booked", "confirmed"):
                continue
            key = (a.patient.id, s.specialty.id)
            if key in seen or rng.random() > 0.24:
                continue
            seen.add(key)
            requested = a.booked_at + timedelta(days=rng.uniform(0, max(1.0, (now - a.booked_at).days)))
            requested = min(requested, now - timedelta(hours=2))
            u = rng.random()
            priority = 1 if u < 0.06 else 2 if u < 0.30 else 3
            close = a.patient.band <= 1
            out.append({
                "patient_id": a.patient.id,
                "specialty_id": s.specialty.id,
                "current_appointment_id": a.id,
                "priority": priority,
                "requested_at": requested,
                "earliest_date": (requested + timedelta(days=1)).date(),
                "short_notice_ok": rng.random() < (0.65 if close else 0.2),
                "priority_set": priority != 3,
            })
        return out


def _poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    limit, k, prod = math.exp(-lam), 0, rng.random()
    while prod > limit:
        k += 1
        prod *= rng.random()
    return k


def generate(today: date, seed: int = 2026) -> World:
    return _Generator(today, seed).run()
