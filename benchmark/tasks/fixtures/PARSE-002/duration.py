import re


def parse_duration(text):
    match = re.match(r'(\d+)h(\d+)m(\d+)s', text)
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds)
