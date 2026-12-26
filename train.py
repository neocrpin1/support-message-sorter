"""Trains the support message sorter and measures it on messages it has never seen.

Run:  python train.py
The first run downloads the data (about 1 MB). Writes model.json and results.json.
"""
import csv, json, re, urllib.request
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
DATA_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"

# The data has 77 topics. A support desk has teams, so each topic is given to one of six.
TOPICS = {
    "Cards": "activate_my_card card_arrival card_linking getting_spare_card card_about_to_expire visa_or_mastercard apple_pay_or_google_pay change_pin pin_blocked disposable_card_limits order_physical_card card_delivery_estimate card_not_working get_physical_card getting_virtual_card get_disposable_virtual_card compromised_card lost_or_stolen_card card_acceptance virtual_card_not_working contactless_not_working",
    "Payments": "card_payment_fee_charged direct_debit_payment_not_recognised transaction_charged_twice request_refund card_payment_not_recognised card_payment_wrong_exchange_rate extra_charge_on_statement Refund_not_showing_up reverted_card_payment? pending_card_payment declined_card_payment",
    "Cash": "wrong_amount_of_cash_received cash_withdrawal_charge declined_cash_withdrawal wrong_exchange_rate_for_cash_withdrawal cash_withdrawal_not_recognised pending_cash_withdrawal atm_support card_swallowed",
    "Transfers": "balance_not_updated_after_cheque_or_cash_deposit transfer_fee_charged transfer_not_received_by_recipient balance_not_updated_after_bank_transfer cancel_transfer beneficiary_not_allowed pending_top_up pending_transfer top_up_reverted top_up_failed failed_transfer declined_transfer transfer_timing automatic_top_up verify_top_up top_up_by_cash_or_cheque top_up_by_card_charge transfer_into_account top_up_by_bank_transfer_charge topping_up_by_card top_up_limits receiving_money",
    "Account": "country_support edit_personal_details why_verify_identity lost_or_stolen_phone verify_source_of_funds age_limit terminate_account passcode_forgotten verify_my_identity unable_to_verify_identity",
    "Currency": "supported_cards_and_currencies fiat_currency_support exchange_charge exchange_via_app exchange_rate",
}
TEAMS = list(TOPICS)
TEAM_OF = {topic: team for team, topics in TOPICS.items() for topic in topics.split()}


def plain(text):
    """Same message without capitals or punctuation, used to find repeats."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def load(name, skip=frozenset()):
    """Reads train.csv or test.csv. Leaves out repeats and anything in `skip`."""
    file = HERE / "data" / f"{name}.csv"
    if not file.exists():
        file.parent.mkdir(exist_ok=True)
        print("downloading", file.name)
        with urllib.request.urlopen(DATA_URL + file.name, timeout=60) as reply:
            file.write_bytes(reply.read())
    messages = {}
    with open(file, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = plain(row["text"])
            if key not in skip:
                messages.setdefault(key, (row["text"], TEAM_OF[row["category"]]))
    return messages


def build(strength, words=None):
    """Turns words into numbers (TF-IDF), then learns a weight per word and team."""
    count = dict(token_pattern=r"[a-z]{2,}", ngram_range=(1, 2), sublinear_tf=True)
    learn = LogisticRegression(C=strength, max_iter=2000, class_weight="balanced")
    if words:
        return make_pipeline(TfidfVectorizer(**count, vocabulary=words), learn)
    return make_pipeline(TfidfVectorizer(**count, min_df=2), SelectKBest(chi2, k=4000), learn)


def train():
    # A test message that also appears in training would be an easy point, so it is dropped.
    train_set = load("train")
    test_set = load("test", skip=train_set.keys())
    x_train, y_train = map(np.array, zip(*train_set.values()))
    x_test, y_test = map(np.array, zip(*test_set.values()))

    # The setting and the word list are chosen with the training messages only.
    folds = StratifiedKFold(4, shuffle=True, random_state=7)
    scores = {c: float((cross_val_predict(build(c), x_train, y_train, cv=folds) == y_train).mean()) for c in (2, 8, 30)}
    best = max(scores, key=scores.get)
    first = build(best).fit(x_train, y_train)
    words = first[0].get_feature_names_out()[first[1].get_support(indices=True)]
    model = build(best, sorted(words)).fit(x_train, y_train)

    order = [list(model.classes_).index(team) for team in TEAMS]
    chances = model.predict_proba(x_test)[:, order]
    return model, order, scores, len(y_train), x_test, y_test, chances


def main():
    model, order, scores, n_train, _, y_test, chances = train()
    true = np.array([TEAMS.index(team) for team in y_test])
    guess, sure = chances.argmax(1), chances.max(1)
    n, right = len(true), int((guess == true).sum())
    biggest = int(np.bincount(true).max())
    levels = []
    for at in range(50, 100, 5):
        auto = sure >= at / 100
        levels.append({"sure": at, "right": int((auto & (guess == true)).sum()), "wrong": int((auto & (guess != true)).sum()), "to_a_person": int((~auto).sum())})
    matrix = [[int(((true == i) & (guess == j)).sum()) for j in range(len(TEAMS))] for i in range(len(TEAMS))]

    words, learn = model[0], model[1]
    weights = {
        word: [round(float(words.idf_[i]), 3), *(round(float(learn.coef_[o][i]), 3) for o in order)]
        for i, word in enumerate(words.get_feature_names_out())
    }
    start = [round(float(learn.intercept_[o]), 4) for o in order]
    (HERE / "model.json").write_text(json.dumps({"teams": TEAMS, "bias": start, "weights": weights}, separators=(",", ":")), encoding="utf-8")
    (HERE / "results.json").write_text(json.dumps({"train": n_train, "test": n, "right": right, "always_guess_biggest_team": biggest, "teams": TEAMS, "matrix": matrix, "levels": levels}, indent=1), encoding="utf-8")

    print(f"trained on {n_train:,} messages, tested on {n:,} others")
    print("cross-validation", {c: round(s, 4) for c, s in scores.items()})
    print(f"right: {right:,} of {n:,} ({right / n:.1%}). Always guessing the biggest team: {biggest / n:.1%}\n")
    print("sure at least   right   wrong   to a person")
    for row in levels:
        print(f"{row['sure']:>12}% {row['right']:>7,} {row['wrong']:>7} {row['to_a_person']:>13}")


if __name__ == "__main__":
    main()
