import re

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_reasoning(content):
    return _THINK_BLOCK.sub("", content).strip()
