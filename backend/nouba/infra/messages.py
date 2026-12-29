"""SMS texts in French and Moroccan Arabic. Nothing is sent: messages go to an
outbox table that a real SMS gateway would read."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Africa/Casablanca")

DAYS_FR = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MONTHS_FR = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre",
             "octobre", "novembre", "décembre"]
DAYS_AR = ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]
MONTHS_AR = ["يناير", "فبراير", "مارس", "أبريل", "ماي", "يونيو", "يوليوز", "غشت", "شتنبر", "أكتوبر",
             "نونبر", "دجنبر"]
HOSPITAL = {"fr": "CHR Atlas (démo)", "ar": "مستشفى أطلس (تجريبي)"}


def when(at: datetime, lang: str) -> tuple[str, str]:
    local = at.astimezone(TZ)
    hour = f"{local.hour:02d}h{local.minute:02d}" if lang == "fr" else f"{local.hour:02d}:{local.minute:02d}"
    if lang == "ar":
        return f"{DAYS_AR[local.weekday()]} {local.day} {MONTHS_AR[local.month - 1]}", hour
    return f"{DAYS_FR[local.weekday()]} {local.day} {MONTHS_FR[local.month - 1]}", hour


def reminder(lang: str, specialty: str, at: datetime, url: str) -> str:
    d, h = when(at, lang)
    if lang == "ar":
        return f"{HOSPITAL['ar']}: تذكير بموعدك ف {specialty} نهار {d} مع {h}. أكد ولا ألغي من هنا: {url}"
    return f"{HOSPITAL['fr']} : rappel de votre rendez-vous de {specialty} le {d} à {h}. Confirmez ou annulez ici : {url}"


def offer(lang: str, specialty: str, at: datetime, expires: datetime, url: str) -> str:
    d, h = when(at, lang)
    _, eh = when(expires, lang)
    if lang == "ar":
        return (f"{HOSPITAL['ar']}: تحرر موعد أقرب ف {specialty} نهار {d} مع {h}. "
                f"إلا بغيتيه جاوب قبل {eh}: {url}")
    return (f"{HOSPITAL['fr']} : un créneau plus proche s'est libéré en {specialty}, le {d} à {h}. "
            f"Répondez avant {eh} : {url}")


def offer_won(lang: str, specialty: str, at: datetime, old: datetime | None) -> str:
    d, h = when(at, lang)
    if lang == "ar":
        tail = f" الموعد القديم ديال {when(old, 'ar')[0]} تلغى." if old else ""
        return f"{HOSPITAL['ar']}: تأكد موعدك الجديد ف {specialty} نهار {d} مع {h}.{tail}"
    tail = f" Votre ancien rendez-vous du {when(old, 'fr')[0]} est libéré pour un autre patient." if old else ""
    return f"{HOSPITAL['fr']} : c'est confirmé, rendez-vous de {specialty} le {d} à {h}.{tail}"


def offer_lost(lang: str, at: datetime) -> str:
    d, _ = when(at, lang)
    if lang == "ar":
        return f"{HOSPITAL['ar']}: الموعد ديال {d} تعطى لمريض آخر. باقي معانا ف لائحة الانتظار وموعدك القديم ما تبدلش."
    return (f"{HOSPITAL['fr']} : le créneau du {d} a été attribué à un autre patient. "
            "Vous restez sur la liste d'attente et votre rendez-vous actuel ne change pas.")


def cancel_ack(lang: str, at: datetime) -> str:
    d, _ = when(at, lang)
    if lang == "ar":
        return f"{HOSPITAL['ar']}: تلغى موعدك ديال {d}. شكرا حيت علمتينا، غادي يتعطى لمريض آخر كيتسنى."
    return (f"{HOSPITAL['fr']} : votre rendez-vous du {d} est annulé. Merci d'avoir prévenu : "
            "le créneau sera proposé à un patient en attente.")
