import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/circles.csv")

X = df.iloc[:,[0,1]] # this is the cooerdinations dataset 
y = df.iloc[:,[2]] # tell you whether that point is a red or blue dot

print(y.shape,X.shape) # (1000, 1) (1000, 2)

# Splitting the data for training and testing
X_train, X_test, y_train, y_test = train_test_split(X,y, train_size=0.8)

# Converting data into tensors
X_train = torch.from_numpy(X_train.to_numpy().copy()).type(torch.float)
X_test = torch.from_numpy(X_test.to_numpy().copy()).type(torch.float)
y_train = torch.from_numpy(y_train.to_numpy().copy()).type(torch.float).squeeze()
y_test = torch.from_numpy(y_test.to_numpy().copy()).type(torch.float).squeeze()


# Creating the model
my_model = nn.Sequential(
    nn.Linear(2,16), # our input layer takes 2 inputs and gives 8 outputs (neurons)
    nn.ReLU(), # Introducing non linearity
    nn.Linear(16,1)
    )

# print(my_model.state_dict())

'''OrderedDict({'0.weight': tensor([
        [-0.1695,  0.3414],
        [-0.5396, -0.2525],
        [ 0.1429,  0.1910],
        [ 0.0549, -0.2825],
        [ 0.5901,  0.0981],
        [ 0.3610, -0.0769],
        [ 0.6976,  0.6718],
        [ 0.3534, -0.2387]]), 
        '0.bias': tensor([-0.1062,  0.1211,  0.2784, -0.1943, -0.6819, -0.3084, -0.6688, -0.3603]), 
        '2.weight': tensor([[ 0.1734, -0.2193,  0.1166, -0.1109, -0.1125,  0.1591,  0.2754, -0.2006]]), 
        '2.bias': tensor([-0.1140])})
        '''

# Selecting binary cross entropy since we have a binary classification problem
loss_fn = nn.BCEWithLogitsLoss()

# Selecting the optimizer
optimizer = torch.optim.Adam(
    params=my_model.parameters(),
    lr=0.01
)


#Creating a function to calculate accuracy
def accuracy(y_true, X_test):
    my_model.eval()

    with torch.no_grad():    
        logits = my_model(X_test).squeeze()

        predictions = torch.round(torch.sigmoid(logits)) # we use sigmoid function to get non linear predictions and rounded it to get 0 or 1 values

        acc = torch.eq(y_true, predictions).sum().item()

    return (acc/len(predictions))*100

epochs = 100


for epoch in range(epochs):
    my_model.train()

    y_pred = my_model(X_train).squeeze() # Squeezing to reduce 1 dimention    

    loss = loss_fn(y_pred, y_train)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if epoch % 10 == 0:
        print(f"epoch {epoch:3d} | Accuracy = {accuracy(y_train, X_train)}")

'''
    epoch  30 | Accuracy = 55.00000000000001
    epoch  40 | Accuracy = 65.5
    epoch  50 | Accuracy = 73.375
    epoch  60 | Accuracy = 84.375
    epoch  70 | Accuracy = 92.25
    epoch  80 | Accuracy = 96.875
    epoch  90 | Accuracy = 99.0
'''


print(f"Accuracy is {accuracy(y_test, X_test)}%") # When using 8 Neurons Accuracy is 60.5% / When using 16 Neurons Accuracy is 99.5%