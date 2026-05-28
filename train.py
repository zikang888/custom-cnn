import os, gc
import numpy as np
import torch
from torchvision import datasets, transforms

from core import Tensor, CrossEntropyLoss, SGD, GD
from cnn_model import create_cnn

BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 0.01
DATA_DIR = "./data"
TRAIN_SUBSET = 5000
TEST_SUBSET = 1000


def load_mnist(data_dir=DATA_DIR):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)
    return train_dataset, test_dataset


def to_numpy(dataset):
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=len(dataset), shuffle=False, num_workers=0
    )
    images, labels = next(iter(loader))
    return images.numpy(), labels.numpy()


def load_cached_numpy(data_dir=DATA_DIR):
    train_img_path = os.path.join(data_dir, "train_images.npy")
    train_lbl_path = os.path.join(data_dir, "train_labels.npy")
    test_img_path = os.path.join(data_dir, "test_images.npy")
    test_lbl_path = os.path.join(data_dir, "test_labels.npy")

    if all(os.path.exists(p) for p in [train_img_path, train_lbl_path, test_img_path, test_lbl_path]):
        print("Loading cached numpy arrays...")
        return (
            np.load(train_img_path), np.load(train_lbl_path),
            np.load(test_img_path), np.load(test_lbl_path),
        )

    print("Loading MNIST dataset...")
    train_dataset, test_dataset = load_mnist(data_dir)

    print("Converting to numpy arrays...")
    train_images, train_labels = to_numpy(train_dataset)
    test_images, test_labels = to_numpy(test_dataset)

    print("Caching numpy arrays...")
    np.save(train_img_path, train_images)
    np.save(train_lbl_path, train_labels)
    np.save(test_img_path, test_images)
    np.save(test_lbl_path, test_labels)

    return train_images, train_labels, test_images, test_labels


def get_batches(images, labels, batch_size, shuffle=True):
    n = len(images)
    indices = np.arange(n)
    if shuffle:
        np.random.shuffle(indices)
    for start in range(0, n, batch_size):
        batch_idx = indices[start:start + batch_size]
        yield images[batch_idx], labels[batch_idx]


def compute_accuracy(logits, labels):
    preds = np.argmax(logits, axis=1)
    return (preds == labels).mean()


def train_epoch(model, loss_fn, optimizer, images, labels, batch_size):
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    num_batches = 0

    for x_batch, y_batch in get_batches(images, labels, batch_size, shuffle=True):
        optimizer.zero_grad()

        x_tensor = Tensor(x_batch, requires_grad=True)
        logits = model.forward(x_tensor)
        loss = loss_fn.forward(logits, y_batch)

        loss.backward()
        optimizer.step()

        total_loss += loss.data
        total_acc += compute_accuracy(logits.data, y_batch)
        num_batches += 1

        if num_batches % 10 == 0:
            gc.collect()

    return total_loss / num_batches, total_acc / num_batches


def evaluate(model, loss_fn, images, labels, batch_size):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    num_batches = 0

    for x_batch, y_batch in get_batches(images, labels, batch_size, shuffle=False):
        x_tensor = Tensor(x_batch, requires_grad=False)
        logits = model.forward(x_tensor)
        loss = loss_fn.forward(logits, y_batch)

        total_loss += loss.data
        total_acc += compute_accuracy(logits.data, y_batch)
        num_batches += 1

    return total_loss / num_batches, total_acc / num_batches


def main():
    train_images, train_labels, test_images, test_labels = load_cached_numpy(DATA_DIR)

    train_images = train_images[:TRAIN_SUBSET]
    train_labels = train_labels[:TRAIN_SUBSET]
    test_images = test_images[:TEST_SUBSET]
    test_labels = test_labels[:TEST_SUBSET]

    print(f"Train: {train_images.shape}, {train_labels.shape}")
    print(f"Test:  {test_images.shape}, {test_labels.shape}")

    print("\nCreating CNN model...")
    model = create_cnn(num_classes=10)
    loss_fn = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9)

    print(f"Total parameters: {sum(p.data.size for p in model.parameters())}")
    print(f"Using optimizer: SGD (lr={LEARNING_RATE}, momentum=0.9)")
    print(f"Batch size: {BATCH_SIZE}, Epochs: {EPOCHS}\n")

    import time
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(
            model, loss_fn, optimizer, train_images, train_labels, BATCH_SIZE
        )
        t1 = time.time()
        test_loss, test_acc = evaluate(
            model, loss_fn, test_images, test_labels, BATCH_SIZE
        )
        t2 = time.time()

        print(f"Epoch {epoch}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} | "
              f"Time: {t1-t0:.1f}s/{t2-t1:.1f}s")

    print("\nTraining complete!")


if __name__ == "__main__":
    main()