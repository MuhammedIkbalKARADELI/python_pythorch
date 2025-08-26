dataset = CatsAndDogsDataset(csv_file=dataFrame, root_dir=path,transform=transforms.ToTensor())

train_len = 4*len(dataset)/5
test_len =  len(dataset)/5

train_set, test_set = torch.utils.data.random_split(dataset,[train_len, test_len])
train_loader = DataLoader(dataset=train_set, batch_size=batch_size, shuffle=True)

test_loader = DataLoader(dataset=test_set, batch_size=batch_size, shuffle=True)


# Model 
model = torchvision.models.googlenet(pretrained = True)  # Load Model
model.to(device=device)

# loss and optimizer 
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Train Network
for epoch in range(num_epochs):
    losses = []

    for batch_idx, (data, targets) in enumerate(tqdm(train_loader)):
        # Get data to cuda if possible
        data = data.to(device=device)
        targets = targets.to(device=device)

        # forward
        scores = model(data)
        loss = criterion(scores, targets)

        # backward
        optimizer.zero_grad()
        loss.backward()

        # gradient descent or adam step
        optimizer.step()
    
    print(f"Cost at epoch {epoch} is {sum(losses)/len(losses)}")

# Check accuracy on training & test to see how good our model
def check_accuracy(loader, model):
    num_correct = 0
    num_samples = 0
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device=device)
            y = y.to(device=device)

            scores = model(x)
            _, predictions = scores.max(1)
            num_correct += (predictions == y).sum()
            num_samples += predictions.size(0)
        
        print(f"Got {num_correct} / {num_samples} with accuracy {float(num_correct) / float(num_samples)*100:.2f}")


    model.train()
    

print("Checking accuracy on Training Set")
check_accuracy(train_loader, model=model)

print("Checking accuracy on Test Set")
check_accuracy(test_loader, model=model)