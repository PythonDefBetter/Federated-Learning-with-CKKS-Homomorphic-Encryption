import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(file_path):
    """
    Load and preprocess dataset
    """

    df = pd.read_csv(file_path)

    # Separate features and labels
    X = df.drop("Diagnosis", axis=1).values
    y = df["Diagnosis"].values

    # Standardize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    return (
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )


def reconstruct_gradient(decrypted_segments):
    """
    Reconstruct full gradient vector from decrypted segments
    """

    parts = []

    for seg in decrypted_segments:
        parts.append(torch.tensor(seg))

    return torch.cat(parts)


def flatten_gradients(model):
    """
    Flatten gradients from model parameters
    """

    grads = []

    for p in model.parameters():
        if p.grad is not None:
            grads.append(p.grad.view(-1))

    return torch.cat(grads)


def set_model_gradients(model, grad_vector):
    """
    Assign gradient vector back to model parameters
    """

    pointer = 0

    for p in model.parameters():

        num_params = p.numel()

        grad_slice = grad_vector[pointer:pointer + num_params]

        p.grad = grad_slice.view_as(p).clone()

        pointer += num_params


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model accuracy
    """

    model.eval()

    with torch.no_grad():

        outputs = model(X_test)

        preds = torch.argmax(outputs, dim=1)

        correct = (preds == y_test).sum().item()

        accuracy = correct / len(y_test)

    return accuracy