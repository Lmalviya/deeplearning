import itertools, random

# 1. Your coverage plan. Edit these lists and press Run.
intents = [
    "refund request",
    "order not delivered",
    "wrong item received",
    "change delivery address",
    "cancel subscription",
]
personas = [
    "a first-time online shopper, worried about being charged twice",
    "a small-business owner who orders in bulk for an office",
    "a non-native English speaker who writes short sentences",
    "an angry customer whose order is two weeks late",
    "an older customer who can't find their order number",
]
details = [
    "",                                      # no extra detail
    "the item was marked final sale",
    "the order was placed 45 days ago",
    "they paid with a gift card",
    "they ask about two orders in one message",
]

# 2. The generation prompt. {placeholders} are filled from the lists above.
TEMPLATE = """You write messages that customers send to an online shop's support chat.
Customer: {persona}
Topic: {intent}
{detail_line}
Write ONE message this customer would send, in their own voice and level of detail.
Do not write the shop's reply. Start with "Customer message:"."""

def build(intent, persona, detail):
    detail_line = f"Include this detail: {detail}." if detail else "No extra detail."
    return TEMPLATE.format(intent=intent, persona=persona, detail_line=detail_line)

grid = list(itertools.product(intents, personas, details))
print(f"{len(intents)} intents x {len(personas)} personas x {len(details)} details "
      f"= {len(grid)} different generation prompts\n")

random.seed(1)
for intent, persona, detail in random.sample(grid, 2):
    print(build(intent, persona, detail))
    print("-" * 70)

# 3. Compare: one fixed instruction sent many times
naive = ["Write a message a customer might send to an online shop's support chat."] * len(grid)
print(f"Fixed instruction: {len(set(naive))} different prompt for {len(naive)} calls. "
      "Only sampling randomness varies the output.")
