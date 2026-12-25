"""Generating IOI prompts.

Every prompt mentions two people, then repeats one of them:

    "When Mary and John went to the store, John gave a drink to" -> " Mary"

S  (subject)         = the repeated name, John
IO (indirect object) = the name mentioned once, Mary. This is the answer.
"""

import random
from dataclasses import dataclass

# Each name must be a single token when it follows a space.
NAMES = [
    "Mary", "John", "Alice", "Tom", "James", "Sarah", "David", "Emma",
    "Michael", "Laura", "Robert", "Anna", "Paul", "Kate", "Mark", "Lisa",
]
PLACES = ["store", "park", "school", "office"]
OBJECTS = ["drink", "book", "ring", "phone"]

# {first} and {second} are the two names in the opening clause.
TEMPLATES = [
    "When {first} and {second} went to the {place}, {s} gave a {object} to",
    "Then, {first} and {second} went to the {place}, and {s} gave a {object} to",
    "After {first} and {second} arrived at the {place}, {s} handed a {object} to",
]


@dataclass
class IOIPrompt:
    text: str
    io: str  # correct answer
    s: str  # repeated name, the tempting wrong answer
    order: str  # "ABBA" (IO comes first) or "BABA" (S comes first)
    template_id: int


def make_prompts(n_pairs: int, seed: int = 0) -> list[IOIPrompt]:
    """Make 2 * n_pairs prompts: each random draw is written in both name orders."""
    rng = random.Random(seed)
    prompts = []
    for i in range(n_pairs):
        template_id = i % len(TEMPLATES)
        io, s = rng.sample(NAMES, 2)
        place, obj = rng.choice(PLACES), rng.choice(OBJECTS)
        for order, first, second in [("ABBA", io, s), ("BABA", s, io)]:
            text = TEMPLATES[template_id].format(
                first=first, second=second, s=s, place=place, object=obj
            )
            prompts.append(IOIPrompt(text, io, s, order, template_id))
    return prompts
