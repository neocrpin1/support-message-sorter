# Support message sorter

Reads a message from a bank customer and sends it to the right team: Cards, Payments, Cash, Transfers, Account or Currency. When it is less than 80% sure, it passes the message to a person.

**[Try it in your browser](https://sahilkumar-dev.vercel.app/demo)**

<img src="docs/demo.png" width="560" alt="The page sorting a message about a cash machine to the Cash team, with the words that decided it">

## Results

Tested on 3,051 messages that were not used in training.

| | Right |
|---|---|
| This model | **96.4%** |
| Always guessing the biggest team | 28.3% |

How sure the model must be is a choice. A higher level means fewer mistakes, but more messages for people to read:

| Must be at least | Sorted right | Sorted wrong | Passed to a person |
|---|---|---|---|
| 50% sure | 2,920 | 87 | 44 |
| **80% sure** (used here) | **2,784** | **24** | **243** |
| 95% sure | 2,458 | 7 | 586 |

At 80%, it sorts 92% of the messages by itself and gets 99.1% of those right.

## How it works

1. **Words to numbers.** Each message becomes a list of its words and word pairs. Rare words count for more (TF-IDF).
2. **Weights.** Logistic regression learns how strongly each word points to each team. "Cash machine" pushes a message towards Cash.
3. **Chances.** The weights add up to a chance for each team, and the highest one wins.
4. **Check.** Below 80%, a person decides.

I chose a simple model because it is small (240 KB), runs in the browser, and can show which words decided each answer.

To keep the test fair, I removed test messages that also appear in training, and chose the settings using the training messages only.

## Run it

Sorting a message needs only Python:

```
python sorter.py "my card still hasn't arrived"
```

The page:

```
python -m http.server 8000 --bind 127.0.0.1
```

Then open http://127.0.0.1:8000.

To train it again and run the tests:

```
pip install -r requirements.txt
python train.py
python -m unittest -v
```

The tests check that the small model gives the same answers as scikit-learn, that the results above are true, and that the page agrees with the Python version.

## Where it fails

- It only knows six bank teams. Ask about the weather and its best guess is Cards, at 77%. That falls below 80%, so a person gets it, but other off-topic messages could get through.
- It looks at words, not meaning, so unusual wording can confuse it.
- It only reads English.

Next I would add examples of off-topic messages, so it can learn to say "none of these".

## Files

| File | What it does |
|---|---|
| `train.py` | Downloads the data, trains the model and measures it |
| `sorter.py` | Sorts one message |
| `index.html`, `sorter.js` | The page |
| `model.json` | The trained weights |
| `results.json` | The full test results |
| `test_sorter.py` | The tests |

## Data and licence

The messages come from [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI (Casanueva et al., 2020), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I grouped its 77 topics into six teams. My code is under the MIT licence.
