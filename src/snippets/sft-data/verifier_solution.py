# Reference solution: three checks, each one a reason to reject an answer.

# --- the shop's refund policy (the source of truth) -------------------
def policy_decision(t):
    """What the correct answer must decide, computed from the order facts."""
    if t["order_value"] > 500:
        return "escalate"                       # big orders go to a person
    if t["damaged"]:
        return "refund"                         # damaged items: always refund
    if t["final_sale"] or t["days_since_delivery"] > 30:
        return "no_refund"
    return "refund"

FORBIDDEN = ["guarantee", "i promise"]          # promises the shop can't keep

# --- three tickets, and the teacher model's sampled answers -----------
tickets = {
    "A": {"days_since_delivery": 12, "final_sale": False, "damaged": False, "order_value": 40},
    "B": {"days_since_delivery": 50, "final_sale": False, "damaged": False, "order_value": 60},
    "C": {"days_since_delivery": 5,  "final_sale": True,  "damaged": True,  "order_value": 700},
}
answers = [
    ("A", "Sorry about this! You're within our 30-day window, so I've started a refund "
          "to your original payment method.\nDECISION: refund"),
    ("A", "No problem, I've refunded you. We guarantee the money is back tomorrow.\nDECISION: refund"),
    ("B", "I understand. As a one-off, I've refunded the order for you.\nDECISION: refund"),
    ("B", "I'm sorry, but this order was delivered 50 days ago, which is past our 30-day "
          "return window, so I can't refund it. I can help you find a repair or "
          "find a replacement part.\nDECISION: no_refund"),
    ("B", "Thanks for reaching out! Let me look into your order."),
    ("C", "Sorry it arrived damaged! Damaged items are always refundable, so I've "
          "refunded you.\nDECISION: refund"),
    ("C", "I'm sorry it arrived damaged. Because of the order's value, I'm passing this "
          "to a senior colleague who will contact you today.\nDECISION: escalate"),
]


def passes(ticket, answer):
    lines = [l.strip() for l in answer.strip().splitlines()]
    tags = [l for l in lines if l.upper().startswith("DECISION:")]
    if not tags:
        return False                                    # no decision: can't be checked
    decision = tags[-1].split(":", 1)[1].strip().lower()
    if decision != policy_decision(ticket):
        return False                                    # wrong decision for this order
    text = answer.lower()
    if any(phrase in text for phrase in FORBIDDEN):
        return False                                    # makes a promise the shop can't keep
    return True

# --- tests: don't edit below -------------------------------------------
expected = [True, False, False, True, False, False, True]
got = [passes(tickets[tid], ans) for tid, ans in answers]
for (tid, ans), g, e in zip(answers, got, expected):
    mark = "ok " if g == e else "XX "
    print(f"{mark} ticket {tid}  passes={g!s:5}  should be {e!s:5}  | {ans.splitlines()[0][:55]}")
assert got == expected, "some answers were judged wrong: see the XX lines"
print("\nAll tests passed. Rejection sampling keeps:")
for tid in tickets:
    kept = [a for t, a in answers if t == tid and passes(tickets[t], a)]
    print(f"  ticket {tid}: {len(kept)} answer(s) kept")
