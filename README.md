# LSTM from scratch

An LSTM built from its gates in PyTorch, tested on two jobs: counting brackets, then writing Shakespeare one letter at a time.

| Question | Answer |
|---|---|
| Can it count brackets? | Yes, 100% correct on the string length it trained on |
| Does it still work on longer strings? | Up to about 50 characters. By 200 it breaks down |
| How close is it to `torch.nn.LSTM`? | 1.93 loss on unseen text against 1.79. Adding a show gate gets it to 1.83 |
| What happens if it always picks its top guess? | Every starting letter ends up in the same loop of text |

## How it works

The network reads one character at a time and keeps a memory `m`. Each gate sees the new character and the memory:

```python
z = torch.cat([char,m],dim=1)
write = torch.tanh(write_layer(z))                  # what to add
forget = torch.sigmoid(forget_layer(z))             # how much old memory to keep
importance = torch.sigmoid(importance_layer(z))     # how much of the new part to add
m = m*forget + importance*write
```

## 1. Counting brackets

It reads a string like `((a)b(c` and gives the depth: the number of `(` minus the number of `)`. The answer is the sum of the memory, and it is only told the final answer, never the steps.

It still keeps the right count after every character:

![Network count follows the real depth](images/counter.png)

## 2. Longer strings

I trained on 20 characters and tested on up to 200 (3 runs of each, 2048 test strings, faint dots are single runs):

![Accuracy falls as strings get longer](images/long_strings.png)

There are two reasons it fails:

**It only learned "add 1" near the depths it saw.** At depth 0 a `(` adds 1.007. At depth 20 it adds 0.025, so it can't count much further.

![Amount one bracket adds at each depth](images/step_size.png)

**The count drifts.** After `(((` and 200 letters, the answer should still be 3. The six networks trained on random strings gave between 2.35 and 6.77.

Training on deeper strings of the same length helped with 1 slot (83% to 96% at length 100) but not with 10 slots (71% to 54%). I expected it to help both. The runs vary a lot, so 3 of each isn't enough to be sure about the 10-slot result.

## 3. Against PyTorch's LSTM

Same text, same memory size (128), same 3000 steps, 3 runs each. The loss is on text neither network trained on. Random guessing is 4.17.

![Loss for the three networks](images/compare.png)

My version has no show gate. Adding one, `show*tanh(m)`, closes about 70% of the gap. It also adds weights (83k to 108k), so some of that could just be from a bigger network.

## 4. Always picking the top guess gets stuck

I noticed that starting from `q` and from `m` gave some of the same lines, word for word. So I started from all 26 letters and wrote 1000 characters from each, with 3 trained networks:

| Picking the next letter | Pairs that share 40+ characters in a row | Samples that repeat themselves |
|---|---|---|
| Always the top guess (`argmax`) | 325 of 325, all 3 networks | 26 of 26, all 3 networks |
| Random, by probability (`multinomial`) | 0 of 325, all 3 networks | 0 of 26, all 3 networks |

With the top guess, one network ended up writing this forever, whatever letter it started from:

```
The proporn of the death the sentle the sently the son
```

## Writing Shakespeare

`LSTMv2.py` trains a bigger `torch.nn.LSTM` (2 layers, 512 memory). My GPU run got to a training loss of 1.20 after 2000 steps. I haven't measured that one on unseen text, so some of it could be memorising. Starting from `q`, it wrote:

```
question of the death,
That with the strangers of the world and man
That thou art too much soldiers and the county
As is the wanton as the people and the sea,
```

The words are real and it looks like verse, but it doesn't mean anything.

## Files

| File | What it does |
|---|---|
| `LSTMv1.py` | The hand-built LSTM. Trains on brackets, then lets you type strings |
| `LSTMv2.py` | The Shakespeare model. Trains, then writes from a prompt you type |

Needs `torch`, and an NVIDIA GPU for `LSTMv2.py`. Save [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) as `data.txt` in this folder.

The graphs and tables in sections 1 to 4 come from separate test scripts that aren't in this repo. They use the same gates as `LSTMv1.py`, but train on batches of strings instead of one at a time.
