import torch
import random



memory = 10
string_length = 20


write_layer = torch.nn.Linear(memory+103,memory) #memory and input are inputs
forget_layer = torch.nn.Linear(memory+103,memory) #memory and input are inputs
show_layer = torch.nn.Linear(memory+103,memory) #memory and input are inputs
importance_layer = torch.nn.Linear(memory+103,memory) #memory and input are inputs

layers = torch.nn.ModuleList([write_layer,forget_layer,show_layer,importance_layer])
optimizer = torch.optim.Adam(layers.parameters(),lr = 0.01)
loss_fn = torch.nn.MSELoss()


def make_example ():
    depth = 0
    chars = []
    for i in range(string_length):
        char = random.choice('()abcdef1234')
        chars.append(char)
        if char == '(':
            depth += 1
        elif char ==')':
            depth -= 1
    return chars,depth

def run (text):
    m = torch.zeros(memory)
    ins = []
    for char in text:
        x = ord(char)
        ins.append(x)
    ins = torch.nn.functional.one_hot(torch.tensor(ins),103).float()
    for x in ins:
        z = torch.cat([x, m])
        write = torch.tanh(write_layer(z))
        forget = torch.sigmoid(forget_layer(z))
        importance = torch.sigmoid(importance_layer(z))
        m = m*forget + importance*write
    output = m.sum()
    return output

for epoch in range(10000):
    example, answer = make_example()
    guess = run(example)
    answer = float(answer)
    loss = loss_fn(guess,torch.tensor(answer))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch %1000 == 0:

        print(loss.item(),epoch)


while(1):

    user_in = input("enter a string")
    print((run(user_in).item()))
