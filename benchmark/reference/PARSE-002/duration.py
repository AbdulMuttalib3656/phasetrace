import re

PATTERN = re.compile(r'(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?')


def parse_duration(text):
    match = PATTERN.fullmatch(text or '')
    if not text or match is None or not any(match.groups()):
        raise ValueError(f'invalid duration: {text!r}')
    hours, minutes, seconds = (int(g) if g else 0 for g in match.groups())
    return hours * 3600 + minutes * 60 + seconds
