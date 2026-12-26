"""Causal user listener: progress acknowledgments do not acquire the floor."""
import re
from .online_asr_v12 import main, role as previous_role

VERSION='causal-listener-small-en-3-progress-prefixes'


def role(text):
    # Normalize only acknowledgment wording. Any remaining factual/result words
    # must still satisfy the complete previous feedback grammar, or claim a turn.
    normalized=re.sub(r"\b(?:(?:i'?m|i am)\s+)?checking(?:\s+(?:it|that))?(?:\s+now)?\b",
                      'checking now', text.lower())
    return previous_role(normalized)


if __name__=='__main__':main(role_classifier=role,version=VERSION)
