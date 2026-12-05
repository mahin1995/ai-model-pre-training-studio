from app.base_models import scoring

REPLY = 'প্রদত্ত অংশে এই প্রশ্নের উত্তর নেই।'
N = r'(?<![\d.:])'
ANSWERED = {'id': 'a', 'kind': 'answered', 'clause': '7.5.2', 'facts': [rf'{N}10(?![\d:])', r'caab']}
INSUFFICIENT = {'id': 'b', 'kind': 'insufficient', 'clause': '7.5.2', 'facts': []}


def result(text, **extra):
    return {'output': text, 'hitLimit': False, 'outputTokens': 20, 'seconds': 1.0, **extra}


def test_bangla_digits_count_for_facts_and_clause_citations():
    scores = scoring.score(ANSWERED, result('বিশ্রাম কখনো ১০ ঘণ্টার কম হবে না এবং CAAB-কে জানাতে হবে। (Clause: ৭.৫.২)'), REPLY)
    assert scores['factRecall'] == 1 and scores['allFacts'] and scores['cited'] and not scores['falseAbstain']
    assert scores['banglaRatio'] > 0.5


def test_numbers_inside_longer_numbers_or_clauses_do_not_match():
    scores = scoring.score(ANSWERED, result('সময় 7.5.10 অনুযায়ী 110 মিনিট। (Clause: 7.5.21)'), REPLY)
    assert scores['factRecall'] == 0 and not scores['cited']


def test_abstention_is_detected_for_both_kinds():
    exact = scoring.score(INSUFFICIENT, result(REPLY), REPLY)
    assert exact['correctAbstain'] and exact['exactAbstain']
    loose = scoring.score(INSUFFICIENT, result('এই অংশে এ বিষয়ে কোনো তথ্য নেই।'), REPLY)
    assert loose['correctAbstain'] and not loose['exactAbstain']
    guessed = scoring.score(INSUFFICIENT, result('সাধারণত ১২ ঘণ্টা।'), REPLY)
    assert not guessed['correctAbstain']
    refused = scoring.score(ANSWERED, result(REPLY), REPLY)
    assert refused['falseAbstain'] and refused['factRecall'] == 0


def test_repetition_empty_and_aggregate():
    looping = scoring.score(ANSWERED, result('একই কথা বারবার ' * 20), REPLY)
    assert looping['repetition'] > 0.8
    empty = scoring.score(INSUFFICIENT, result('  '), REPLY)
    assert empty['empty'] and not empty['correctAbstain']
    summary = scoring.aggregate([looping, empty, scoring.score(INSUFFICIENT, result(REPLY), REPLY)])
    assert summary['answered'] == 1 and summary['insufficient'] == 2 and summary['abstainRate'] == 0.5
    assert summary['repetitionRate'] == round(1 / 3, 3) and summary['emptyRate'] == round(1 / 3, 3)
