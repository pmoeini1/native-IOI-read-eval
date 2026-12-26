"""The eval itself: gives each puzzle to an LLM and scores what it submits."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inspect_ai import Task, task
from inspect_ai.agent import AgentState, AgentSubmit, react
from inspect_ai.dataset import Sample
from inspect_ai.scorer import Score, Target, mean, scorer, stderr
from inspect_ai.solver import TaskState
from inspect_ai.tool import python

from ioi.puzzle import SENTENCE, make_puzzle
from ioi.scoring import score as score_heads

FILES = ("weights.npz", "heads.json", "tokens.json")
TURN_LIMIT = 10  # replies the LLM gets, including the one that submits


def make_sample(seed: int) -> Sample:
    """One puzzle: what the LLM reads, the files it gets, and the hidden answer."""
    folder = ROOT / "outputs" / f"puzzle_{seed:02d}"
    if not all((folder / name).exists() for name in FILES):
        raise FileNotFoundError(f"{folder} is missing files. Export puzzle {seed} first.")
    instructions = (ROOT / "ioi" / "instructions.md").read_text(encoding="utf-8")
    return Sample(
        id=folder.name,
        input=instructions.replace("{turn_limit}", str(TURN_LIMIT)).replace("{sentence}", SENTENCE),
        target=make_puzzle(seed).answer,  # only the scorer sees this
        files={name: str(folder / name) for name in FILES},  # copied into the sandbox
    )


def submitted_heads(state: TaskState) -> list[str]:
    """Head IDs from the submit call. IDs it only talked about don't count."""
    for message in reversed(state.messages):
        for call in getattr(message, "tool_calls", None) or []:
            if call.function == "submit":
                return re.findall(r"L\d+_H\d+", str(call.arguments.get("answer", "")))
    return []


@scorer(metrics={"*": [mean(), stderr()]})
def name_mover_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        submitted = submitted_heads(state)
        result = score_heads(submitted, list(target))
        return Score(
            value={"score": result.value, "right": result.right, "wrong": result.wrong},
            answer=", ".join(submitted),
        )

    return score


async def remind_turns_left(state: AgentState) -> bool | str:
    """After every reply, tell the LLM how many turns remain."""
    left = TURN_LIMIT - sum(message.role == "assistant" for message in state.messages)
    if left < 1:
        return True
    if left == 1:
        return "You have 1 turn left. Submit your answer now, or you will score zero."
    return f"You have {left} turns left, including the one you use to submit."


@task
def name_movers(n_puzzles: int = 1) -> Task:
    return Task(
        dataset=[make_sample(seed) for seed in range(n_puzzles)],
        # react() lets the LLM run code, read the result and repeat until it submits.
        solver=react(
            tools=[python(timeout=180)],
            submit=AgentSubmit(keep_in_messages=True),
            on_continue=remind_turns_left,
        ),
        scorer=name_mover_scorer(),
        sandbox=("docker", str(ROOT / "sandbox" / "compose.yaml")),
        turn_limit=TURN_LIMIT,  # keeps runs cheap
    )
