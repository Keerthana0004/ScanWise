import pickle

# Open the pickle file in read-binary mode
with open("qr_codes_29_labels.pkl", "rb") as file:
    data = pickle.load(file)

# Print the loaded object
print(data)

