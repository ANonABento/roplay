"""What people really say to the G2: utterance texts for the speech data (exact transcripts, as spoken).

    python scripts/speech/texts.py --out texts.jsonl [--n-train 9000 --n-test 400 --seed 1218]

Templates + slot lists + hand-written (LLM-authored) sentence pools, by category:
pick, readback, persona, stop, chitchat, see, greet, nav, food, open. Hesitant / correcting variants are made by
inserting fillers ("uh, the, um, red one") and mid-sentence corrections into the text itself, so the transcript
always matches what is said.

Held-out texts never appear in training, except the closed sets of short command words (stop, yes/no read-backs,
greetings: "stop" has to be trained and tested; for those the held-out property is the speaker). The hand-written pools are split by a fixed hash (20 % test), the 12-12
STT set (docs/research/stt_set_1212.md) is test only, and any generated test string that also comes out of the
training generator is dropped from training (normalised text match).

Each line: {"id", "text", "cat", "items": [item names said, for item-name accuracy], "style_text": plain|filler|correction,
            "split": train|test}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# --- vocabulary -----------------------------------------------------------------------------------------------------
# Scorecard kinds (docs/research/scorecard_1212.md), demo 1/2 props (configs/venues/props.yaml) and the fast-food list
# (configs/vocab/fast_food.yaml). (name, plural-ok)
ITEMS = [
    "can", "coke can", "soda can", "half-empty can", "empty can", "full can", "Rubik's cube", "cube", "red cube",
    "blue cube", "green cube", "clear bottle", "water bottle", "bottle", "plastic bottle", "paper cup", "cup",
    "yellow ball", "white ball", "tennis ball", "ping pong ball", "ball", "black sock", "sock", "flashlight",
    "long screw", "screw", "mug", "coffee mug", "burger box", "burger", "drink", "Sprite", "Diet Coke", "ginger ale",
    "root beer", "sparkling water", "tonic water", "Coke", "fry carton", "fries", "tray", "lid", "spoon", "marker",
    "banana", "apple", "orange", "lemon", "toy car", "remote", "phone", "box", "small box", "towel", "napkin",
    "shirt", "t-shirt", "glasses case", "tape", "scissors", "stapler", "book", "notebook", "pen",
]
COLOURS = ["red", "blue", "green", "yellow", "black", "white", "orange", "purple", "pink", "silver", "grey", "brown"]
WHERE_ITEM = ["on the left", "on the right", "in the middle", "at the back", "in front", "next to the cup",
              "closest to you", "closest to me", "near the edge", "behind the bottle", "by the bin", "over there"]
DEST = ["in the bin", "into the bin", "in the basket", "on the tray", "on the plate", "in the box", "on the shelf",
        "on the top shelf", "on the left", "on the right", "next to the mug", "over here", "in front of me",
        "back where it was", "in the trash", "on the table", "in my hand"]
PICK_T = [
    "put the {item} {dest}", "pick up the {item}", "grab the {item}", "can you grab the {item}",
    "could you pick up the {item} and put it {dest}", "please put the {item} {dest}", "hand me the {item}",
    "give me the {item}", "can I have the {item}", "move the {item} {dest}", "take the {item} {where}",
    "grab the {item} {where} and put it {dest}", "I want the {item}", "get me the {item} please",
    "pick up the {item} {where}", "the {item} goes {dest}", "throw the {item} away", "can you throw away the {item}",
    "put that {item} {dest}", "now the {item}", "next one, the {item}", "and the {item} too", "can you grab that {item}",
    "the {colour} one {where}", "put the {colour} {item} {dest}", "grab the {colour} one", "clean up the table",
    "put everything {dest}", "pick up all the {item}s", "first the {item}, then the {item2}",
    "put the {item} and the {item2} {dest}", "bring me the {item}", "is that the {item}? grab it",
    "could you please clear the {item} off the table", "take the {item} out of the box",
]
READBACK = [
    "yes", "yeah", "yep", "yes please", "yes, that one", "that's right", "correct", "exactly", "sure", "uh huh",
    "yeah, go ahead", "go ahead", "do it", "okay", "ok, yes", "perfect", "no", "nope", "no, the other one",
    "no, not that one", "no, the {item}", "not the {item}, the {item2}", "no, I said the {item}", "wrong one",
    "no, the one on the left", "no, the one on the right", "nah", "no thanks", "yes, the {item}", "right, the {item}",
    "uh, yes", "um, no", "sorry, what?", "no wait, yes", "yes, two of them", "just one", "both", "neither",
]
PERSONAS = ["Glagios", "Mateo", "Rookie", "robot", "buddy", "G2", "hey robot", "Burnout", "Hothead"]
PERSONA_T = [
    "hey {p}", "hi {p}", "hello {p}", "{p}, can you help me", "{p}, put the {item} {dest}", "{p}, stop",
    "what's up {p}", "{p}, are you listening?", "thanks {p}", "good job {p}", "{p}, what's your name?",
    "is your name {p}?", "okay {p}, grab the {item}", "{p}, come here", "{p}, look at me", "excuse me {p}",
    "{p}, wait", "nice to meet you {p}", "{p}, how are you today?", "bye {p}",
]
STOP = ["stop", "stop!", "wait", "wait wait wait", "hold on", "hold on a second", "stop stop stop", "never mind",
        "cancel that", "cancel", "stop right there", "don't do that", "no stop", "pause", "freeze", "hang on",
        "wait a second", "stop moving", "okay stop", "actually, never mind", "hold up", "stop, stop", "not yet",
        "wait, don't", "that's enough", "leave it", "put it down", "let go", "halt", "one second"]
GREET = ["hi", "hello", "hello there", "hi there", "hey", "good morning", "good afternoon", "good evening",
         "how are you?", "how's it going?", "nice to meet you", "what's up?", "hey, how are you doing?",
         "hi, I'm {name}", "my name is {name}", "hello, I'm {name}, nice to meet you", "bye", "goodbye",
         "see you later", "see you tomorrow", "have a good one", "thank you", "thanks a lot", "thanks, that's all",
         "good night", "long time no see", "hiya", "morning!", "yo"]
NAMES = ["Sam", "Priya", "Kevin", "Mina", "Jae", "Lucas", "Fatima", "Chen", "Oluwaseun", "Siobhan", "Diego", "Yuki",
         "Hannah", "Ahmed", "Marta", "Tom", "Aisha", "Ravi", "Emma", "Kenji", "Sofia", "Liam", "Nadia", "Carlos"]
SEE_T = [
    "what do you see?", "what's on the table?", "what am I holding?", "what colour is the {item}?",
    "how many {item}s are there?", "where is the {item}?", "can you see the {item}?", "is there a {item}?",
    "what's that?", "what's next to the {item}?", "which one is the {item}?", "do you see my hand?",
    "how many fingers am I holding up?", "what colour is my shirt?", "is the {item} empty?", "is that a {item}?",
    "what's in the bin?", "what's left on the table?", "can you look at the table?", "look at me",
    "what's in front of you?", "can you read that label?", "which one is closer?", "is that {colour}?",
]
NAV_PLACES = ["the kitchen", "the door", "the table", "the counter", "the shelf", "the charger", "the window",
              "the living room", "the front", "the back", "room two", "the hallway", "the bathroom", "the office",
              "the fridge", "the couch", "the entrance", "the corner", "the bin", "the meeting room"]
NAV_T = ["go to {place}", "follow me", "come here", "come with me", "go back", "turn around", "go to {place} please",
         "can you go to {place}?", "take this to {place}", "move forward", "back up a little", "turn left",
         "turn right", "stop following me", "wait here", "stay there", "come closer", "move a bit to the left",
         "go back to {place}", "let's go to {place}", "head over to {place}", "drive to {place}",
         "bring the {item} to {place}", "follow me to {place}", "go home", "go charge", "keep going",
         "a little more", "that's close enough", "get out of the way please"]
FOOD = ["burger", "cheeseburger", "double cheeseburger", "veggie burger", "chicken sandwich", "chicken wrap",
        "fries", "large fries", "onion rings", "nuggets", "six nuggets", "wings", "salad", "milkshake",
        "chocolate milkshake", "sundae", "combo", "number two combo"]
DRINKS = ["Coke", "Diet Coke", "Coca-Cola", "Sprite", "lemonade", "iced tea", "ginger ale", "root beer",
          "sparkling water", "water", "orange juice", "smoothie", "coffee", "tonic water"]
SIZES = ["small", "medium", "large", "a small", "a large", "a medium"]
FOOD_T = [
    "can I get a {food}", "I'd like a {food} and a {drink}", "one {food} please", "a {food} with no onions",
    "can I have a {size} {drink}", "I'll have the {food}", "a {drink} please", "what drinks do you have?",
    "do you have {drink}?", "make that two", "make it a combo", "a {food}, {size} fries and a {drink}",
    "two {food}s and a {drink}", "can I get a {drink} with no ice", "actually, make that a {drink}",
    "that's all, thanks", "for here", "to go please", "what's on the menu?", "how much is the {food}?",
    "can you get me a {drink} from the shelf?", "grab me a {drink}", "I want a {drink}", "{drink}, please",
    "one {food} and two {drink}s", "is the {food} spicy?", "could I get extra ketchup?", "can I change my order?",
    "a {size} {drink} and a {food}, please", "hmm, I'll take a {drink}", "a {food}, hold the pickles",
    "what do you recommend?", "do you have anything vegetarian?", "is that everything? yes", "no {food}, just a {drink}",
]
FILLERS = ["uh", "um", "er", "hmm", "like", "uhh", "umm"]

# Hand-written pools (LLM-authored, 12-18). Split by hash: ~20 % test.
CHITCHAT = """what can you do?|where are you from?|tell me a joke|what's your favourite colour?|are you a robot?|
how old are you?|who made you?|do you like your job?|can you dance?|can you wave at me?|can you nod?|can you bow?|
show me that you're thinking|shake your head|what time is it?|what's the weather like today?|are you tired?|
do you dream?|what's your favourite food?|do you eat?|can you sing a song?|you're doing great|that was impressive|
that was slow|you can do better than that|why did you stop?|what are you doing?|what are you thinking about?|
are you happy?|do you have feelings?|how strong are you?|can you lift heavy things?|how fast can you move?|
what's your battery at?|do you sleep?|do you have a family?|what's your job here?|how long have you worked here?|
I'm doing great, thanks for asking|I'm a bit tired today|it's my birthday today|I just got back from lunch|
this is my friend|my kid wants to say hi|can you say hello to my daughter?|you're funny|you're kind of creepy|
say something nice|tell me a fun fact|what's two plus two?|how do you spell robot?|do you speak Korean?|
can you speak Spanish?|say that again|sorry, I didn't catch that|can you speak louder?|can you talk slower?|
what did you say?|repeat that please|you misheard me|that's not what I said|I said the other one|
what's your favourite movie?|do you like music?|what music do you like?|have you been outside?|
do you like people?|are you going to take over the world?|is it hard to pick things up?|why are your hands like that?|
how many cameras do you have?|can you see in the dark?|are you listening to me?|are you recording this?|
can you turn your head?|look over there|look at the door|can you smile?|you look cool|I like your voice|
your voice is weird|why do you sound like that?|can you change your voice?|be quiet for a moment|
you talk too much|just do it quietly|okay, I'm leaving now|I'll be right back|don't go anywhere|
what should we do next?|are you done?|is it finished?|how long will it take?|hurry up please|take your time|
careful, that's fragile|gently|slowly please|faster|be careful with that|watch out|mind the edge|
did you drop it?|you dropped it|try again|one more time|that's perfect|well done|nice catch|
oh no|oops|whoa|wow|no way|seriously?|really?|cool|awesome|great job|thank you so much""".replace("\n", "").split("|")
OPEN = """I think the meeting got moved to three o'clock this afternoon.|
We should probably order more cups before the weekend rush.|
My sister is visiting from Manchester next week, so I'll be out on Friday.|
The train was twenty minutes late again this morning.|
Can you believe it's already the end of the year?|
I left my keys somewhere in the office, have you seen them?|
The coffee machine on the second floor is broken again.|
Let's try it one more time and see if it works better.|
I'm not sure that's going to fit in the box.|
Honestly, I thought it would take a lot longer than that.|
We need to finish the demo before the investors arrive tomorrow.|
It's way too cold in here, can somebody turn the heating up?|
I've been working on this project for almost three months now.|
The kids loved the robot at the science fair last year.|
If you have a minute later, I'd like to show you something.|
Could you remind me to call my mom at six?|
That restaurant down the street has the best noodles in town.|
I don't know, maybe we should ask someone else.|
The package should arrive sometime between noon and four.|
He said he would be here by now, but he's always late.|
Let me know when you're ready and we'll get started.|
We tried that last week and it didn't really work.|
My phone is almost dead, do you have a charger?|
I think it's going to rain later, you should bring an umbrella.|
The new office is bigger, but the commute is much worse.|
I'll have to check my calendar and get back to you.|
There's a lot of noise in here today, isn't there?|
She's been learning to play the piano for two years.|
I can't remember if I locked the front door.|
We're out of milk again, somebody needs to go to the store.|
That was the best football match I've seen in ages.|
Do you want to grab lunch together on Thursday?|
The printer keeps jamming every time I use it.|
I'm going to take a short break and come back in ten minutes.|
Please make sure everything is cleaned up before you leave.|
It took me forever to find a parking spot this morning.|
The flight to Seoul leaves at eleven forty tonight.|
I really like how the lights look in the evening.|
We should write that down so we don't forget.|
Turn the music down a little, I can barely hear myself think.|
My grandfather used to fix radios in his garage.|
Is anyone using this chair, or can I take it?|
I'll take the blue one if nobody else wants it.|
The test results should be back by Monday.|
There are about forty people coming to the party.|
Can you pass me that notebook on the desk?|
I've never seen a robot move like that before.|
That's interesting, I didn't know it could do that.|
We're running a little behind schedule today.|
Let's meet in the lobby at half past nine.|
I'm allergic to peanuts, so please check the label.|
The battery lasts about four hours on a full charge.|
Somebody left the window open all night.|
I prefer tea in the morning and coffee after lunch.|
The store closes at nine on weekdays and eight on Sundays.|
My dog gets really excited when the doorbell rings.|
I need to send this email before the end of the day.|
Could you speak a little more slowly, please?|
It's not working, I think something is stuck.|
That song has been stuck in my head all week.|
The elevator is out of order, we'll have to take the stairs.|
I bought these shoes on sale for half the price.|
We should celebrate when the project is finished.|
I'm not hungry right now, maybe later.|
Hold the door for me, my hands are full.|
The view from the top floor is amazing at sunset.|
It's my first day here, so I'm still figuring things out.|
I think I'll walk home today, it's nice outside.|
Can you believe how expensive everything has gotten?|
He fixed the bike in about ten minutes.|
Let's put the heavy boxes on the bottom shelf.|
I'll be honest, I have no idea how this works.|
The baby finally fell asleep, so let's keep it down.|
This sandwich is way better than the one I had yesterday.|
Why don't we try the other way around?|
I heard they're opening a new cafe on the corner.|
I'm counting on you to get this done by Friday.|
My brother lives in Toronto, but he grew up in Lagos.|
I always forget where I put my glasses.|
Can we reschedule for next Tuesday instead?|
The lights in the hallway keep flickering.|
I got a new job at the hospital downtown.|
We should probably leave soon to beat the traffic.|
I think the robot did a pretty good job, all things considered.|
The weather in Sydney was perfect when we visited.|
I'm trying to drink more water and less soda.|
Don't worry about it, it happens to everyone.|
There's a spare key under the flower pot.|
Are you coming to the dinner on Saturday night?|
I'll explain everything once everyone gets here.|
That's the third time this week the internet has gone down.|
We sold almost two hundred burgers at lunch today.|
My hands are a bit sticky, I need to wash them.|
The bus stop is just around the corner from here.|
I love the smell of fresh bread in the morning.|
Please don't touch that, it's still hot.|
I wonder what the robot thinks about all of this.|
It's a long story, I'll tell you later.""".replace("\n", "").split("|")
CORRECT = ["no wait", "sorry, I mean", "actually", "no, sorry", "I mean", "uh no", "wait, no", "scratch that"]


def _test_pool(s: str) -> bool:
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % 5 == 0


def stt_1212_lines():
    p = REPO / "docs/research/stt_set_1212.md"
    out = []
    for line in p.read_text().splitlines():
        m = re.match(r"\d+\. (.+)", line.strip())
        if m:
            out.append(m.group(1))
    return out


def norm(t: str) -> str:
    t = t.lower().replace("-", " ")
    t = re.sub(r"[^a-z0-9' ]", " ", t)
    return " ".join(t.split())


def fill(t: str, r: random.Random) -> tuple:
    """Fill slots; -> (text, items said)."""
    items = []

    def item():
        x = r.choice(ITEMS)
        items.append(x)
        return x
    out = t
    while "{item}" in out:
        out = out.replace("{item}", item(), 1)
    while "{item2}" in out:
        out = out.replace("{item2}", item(), 1)
    for k, pool in (("{dest}", DEST), ("{where}", WHERE_ITEM), ("{colour}", COLOURS), ("{p}", PERSONAS),
                    ("{name}", NAMES), ("{place}", NAV_PLACES), ("{food}", FOOD), ("{drink}", DRINKS),
                    ("{size}", SIZES)):
        while k in out:
            v = r.choice(pool)
            if k in ("{food}", "{drink}"):
                items.append(v)
            out = out.replace(k, v, 1)
    return out, items


def hesitate(text: str, r: random.Random) -> str:
    """'put the red cube in the bin' -> 'put the, uh, the red cube in the bin' / 'um, put the red cube in the bin'."""
    w = text.split()
    if len(w) < 2:
        return f"{r.choice(FILLERS)}, {text}"
    for _ in range(r.choice([1, 1, 2])):
        i = r.randrange(0, len(w))
        f = r.choice(FILLERS)
        if r.random() < 0.4 and i > 0:
            w.insert(i, f"{f}, {w[i - 1]}")  # repeat the word before: "the, uh, the"
        else:
            w.insert(i, f + ",")
    return re.sub(r",\s*$", "", " ".join(w))


def correction(text: str, items: list, r: random.Random) -> tuple:
    """Swap an item mid-sentence: 'put the cup, no wait, the yellow ball in the bin'."""
    if not items:
        return f"{text}, {r.choice(CORRECT)}, {text}", items
    old = items[0]
    new = r.choice([x for x in ITEMS if x != old])
    i = text.find(old)
    if i < 0:
        return text, items
    t = text[:i + len(old)] + f", {r.choice(CORRECT)}, the {new}" + text[i + len(old):]
    return t, items + [new]


GEN = {  # category -> (weight, templates)
    "pick": (30, PICK_T), "readback": (7, READBACK), "persona": (6, PERSONA_T), "stop": (7, STOP),
    "greet": (6, GREET), "see": (7, SEE_T), "nav": (8, NAV_T), "food": (12, FOOD_T),
    "chitchat": (8, None), "open": (9, None),
}


CLOSED = ("stop", "readback", "greet")  # short command words: the same words must be in train and test
REPEAT = CLOSED + ("chitchat", "open")


def make(n: int, split: str, r: random.Random, exclude: set) -> list:
    cats = list(GEN)
    w = [GEN[c][0] for c in cats]
    out, seen = [], set()
    tries = 0
    while len(out) < n and tries < n * 50:
        tries += 1
        c = r.choices(cats, w)[0]
        if c == "chitchat":
            pool = [s for s in CHITCHAT if _test_pool(s) == (split == "test")]
            text, items = r.choice(pool), []
        elif c == "open":
            pool = [s for s in OPEN if _test_pool(s) == (split == "test")]
            text, items = r.choice(pool), []
        else:
            text, items = fill(r.choice(GEN[c][1]), r)
        style = "plain"
        x = r.random()
        if c not in ("stop", "open") and x < 0.15:
            text, style = hesitate(text, r), "filler"
        elif c in ("pick", "food", "readback") and x < 0.22:
            text, items = correction(text, items, r)
            style = "correction"
        if r.random() < 0.5 and text[0].isalpha():
            text = text[0].upper() + text[1:]
        k = norm(text)
        closed = c in CLOSED and style == "plain"
        if k in seen or (k in exclude and not closed):
            continue
        # closed sets and the hand-written pools repeat in training (other speakers); every test text is unique
        if split == "test" or c not in REPEAT:
            seen.add(k)
        out.append({"text": text, "cat": c, "items": items, "style_text": style, "split": split})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=9000)
    ap.add_argument("--n-test", type=int, default=400)
    ap.add_argument("--seed", type=int, default=1218)
    a = ap.parse_args()
    test = [{"text": s, "cat": "stt1212", "items": [], "style_text": "plain", "split": "test"} for s in stt_1212_lines()]
    test += make(a.n_test - len(test), "test", random.Random(a.seed + 1), set())
    excl = {norm(t["text"]) for t in test}
    train = make(a.n_train, "train", random.Random(a.seed), excl)
    rows = test + train
    for i, t in enumerate(rows):
        t["id"] = f"{t['split'][:2]}{i:05d}"
    with open(a.out, "w") as f:
        for t in rows:
            f.write(json.dumps(t) + "\n")
    from collections import Counter
    print("test", len(test), dict(Counter(t["cat"] for t in test)))
    print("train", len(train), dict(Counter(t["cat"] for t in train)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
