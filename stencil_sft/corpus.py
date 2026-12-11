"""Finite print jobs, held-out material/finish pairs, and a semantic oracle."""

from dataclasses import dataclass
from itertools import product
import random
import re


STOCKS = ("paper", "foil", "linen")
FINISHES = ("matte", "gloss", "emboss")
INKS = ("blue", "gold", "black")
HUMIDITIES = ("dry", "damp")
HELD_OUT = frozenset({("paper", "emboss"), ("foil", "matte"), ("linen", "gloss")})
PREP = {"paper": "LOAD", "foil": "SEAL", "linen": "PRESS"}
FINISH = {"matte": "SET", "gloss": "CURE", "emboss": "STAMP"}
PREP_WORDS = frozenset(PREP.values()) | {"FAN"}
FINISH_WORDS = frozenset(FINISH.values())
INK_WORDS = frozenset(word.upper() for word in INKS)
SYSTEM = (
    "You compile Stencil print jobs. Output exactly three uppercase words PREP INK FINISH. "
    "Paper prep is LOAD, or FAN if damp. Foil is SEAL. Linen is PRESS. "
    "Use the requested ink. Matte finish is SET, gloss is CURE, emboss is STAMP."
)
REQUESTS = (
    "Print on {stock} in {ink} with a {finish} finish. The stock is {humidity}.",
    "Stock {stock}, ink {ink}, finish {finish}, moisture {humidity}.",
    "The {humidity} {stock} needs a {finish} finish and {ink} ink.",
    "Use {ink} ink and a {finish} finish on this {humidity} sheet of {stock}.",
)


def request_messages(request):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": request}]


@dataclass(frozen=True)
class Job:
    stock: str
    finish: str
    ink: str
    humidity: str

    @property
    def target(self):
        prep = "FAN" if self.stock == "paper" and self.humidity == "damp" else PREP[self.stock]
        return f"{prep} {self.ink.upper()} {FINISH[self.finish]}"

    @property
    def key(self):
        return f"{self.stock}-{self.finish}-{self.ink}-{self.humidity}"


@dataclass(frozen=True)
class Example:
    job: Job
    template: int

    @property
    def request(self):
        return REQUESTS[self.template].format(**vars(self.job))

    @property
    def messages(self):
        return request_messages(self.request)


def corpus(seed=123):
    jobs = [Job(*values) for values in product(STOCKS, FINISHES, INKS, HUMIDITIES)]
    training, wording, composition = [], [], []
    for job in jobs:
        if (job.stock, job.finish) in HELD_OUT:
            composition.append(Example(job, 0))
        else:
            training.extend(Example(job, template) for template in range(3))
            wording.append(Example(job, 3))
    random.Random(seed).shuffle(training)
    return {"train": training, "wording": wording, "composition": composition}


def parse(answer):
    """Accept exactly three domain tokens separated by horizontal whitespace."""
    words = re.fullmatch(r"([A-Z]+)[ \t]+([A-Z]+)[ \t]+([A-Z]+)", answer.strip(" \t\r\n"))
    if not words:
        return None
    prep, ink, finish = words.groups()
    if prep not in PREP_WORDS or ink not in INK_WORDS or finish not in FINISH_WORDS:
        return None
    return prep, ink, finish


def assess(answer, job):
    parsed = parse(answer)
    expected = tuple(job.target.split())
    return {
        "parse": parsed is not None,
        "exact": answer == job.target,
        "semantic": parsed == expected,
        "prep": parsed is not None and parsed[0] == expected[0],
        "ink": parsed is not None and parsed[1] == expected[1],
        "finish": parsed is not None and parsed[2] == expected[2],
    }
