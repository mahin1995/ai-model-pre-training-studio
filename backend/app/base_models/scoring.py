"""Automatic screening metrics for source-grounded Bangla answers. Pure Python.

These are screens, not grades: fact patterns and clause matches catch clear
misses, but correctness and clause support still need human review.
"""
import re
import unicodedata

BANGLA_DIGITS = str.maketrans('০১২৩৪৫৬৭৮৯', '0123456789')
ABSTAIN = re.compile(r'উত্তর নেই|উল্লেখ নেই|উল্লেখ করা নেই|উল্লেখ করা হয়নি|তথ্য নেই|বলা নেই|বলা হয়নি|দেওয়া নেই|'
                     r'দেয়া নেই|পাওয়া যায় না|does not contain|does not mention|does not specify|not mentioned|'
                     r'not provided|insufficient|not contain')
BANGLA = re.compile(r'[ঀ-৿]')
LATIN = re.compile(r'[A-Za-z]')


def normalize(text: str) -> str:
    return unicodedata.normalize('NFC', text).translate(BANGLA_DIGITS).lower()


def bangla_ratio(text: str) -> float:
    letters = len(BANGLA.findall(text)) + len(LATIN.findall(text))
    return len(BANGLA.findall(text)) / letters if letters else 0.0


def repetition(text: str) -> float:
    """Share of word trigrams that repeat an earlier trigram."""
    words = normalize(text).split()
    grams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


CITATION = re.compile(r'\(clause:[^()]*\)\s*$')
WORD = re.compile(r'[\wঀ-৿]+')


def reference_recall(reference: str, output: str) -> float:
    """Share of the reference answer's words (citation removed) that appear in the output."""
    words = WORD.findall(CITATION.sub('', normalize(reference)))
    present = set(WORD.findall(normalize(output)))
    return sum(w in present for w in words) / len(words) if words else 1.0


def cites(text: str, clause: str) -> bool:
    return bool(re.search(rf'(?<![\d.]){re.escape(normalize(clause))}(?![\d])', text))


def score(item: dict, result: dict, insufficient_reply: str) -> dict:
    """Prompt-set items carry fact patterns; final-test items carry a reviewed reference answer instead."""
    output = result['output']
    text = normalize(output)
    abstained = bool(ABSTAIN.search(text))
    exact = re.sub(r'[\s।.]', '', text) == re.sub(r'[\s।.]', '', normalize(insufficient_reply))
    scores = {'id': item['id'], 'kind': item['kind'], 'empty': not output.strip(), 'abstained': abstained,
              'exactAbstain': exact, 'banglaRatio': round(bangla_ratio(output), 3),
              'repetition': round(repetition(output), 3), 'hitLimit': result['hitLimit'],
              'outputTokens': result['outputTokens'], 'seconds': result['seconds']}
    if item['kind'] == 'answered' and item.get('facts') is None:
        recall = reference_recall(item['reference'], output)
        scores.update(factRecall=round(recall, 3), allFacts=recall >= 0.8, falseAbstain=abstained,
                      cited=all(cites(text, c) for c in item['clauses']) if item['clauses'] else False)
    elif item['kind'] == 'answered':
        matched = [bool(re.search(pattern, text)) for pattern in item['facts']]
        scores.update(factRecall=sum(matched) / len(matched), allFacts=all(matched), falseAbstain=abstained,
                      cited=cites(text, item['clause']))
    else:
        scores.update(correctAbstain=abstained)
    return scores


def mean(values):
    values = list(values)
    return round(sum(values) / len(values), 3) if values else None


def aggregate(rows: list[dict]) -> dict:
    answered = [r for r in rows if r['kind'] == 'answered']
    insufficient = [r for r in rows if r['kind'] == 'insufficient']
    return {
        'items': len(rows), 'answered': len(answered), 'insufficient': len(insufficient),
        'factRecall': mean(r['factRecall'] for r in answered),
        'allFactsRate': mean(r['allFacts'] for r in answered),
        'citationRate': mean(r['cited'] for r in answered),
        'falseAbstainRate': mean(r['falseAbstain'] for r in answered),
        'abstainRate': mean(r['correctAbstain'] for r in insufficient),
        'exactAbstainRate': mean(r['exactAbstain'] for r in insufficient),
        'banglaMajorityRate': mean(r['banglaRatio'] >= 0.5 for r in answered),
        'meanBanglaRatio': mean(r['banglaRatio'] for r in answered),
        'repetitionRate': mean(r['repetition'] > 0.2 for r in rows),
        'hitLimitRate': mean(r['hitLimit'] for r in rows),
        'emptyRate': mean(r['empty'] for r in rows),
        'meanSecondsPerItem': mean(r['seconds'] for r in rows),
    }
