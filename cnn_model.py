from core import Sequential, Conv2d, ReLU, MaxPool2d, Flatten, Linear


def create_cnn(num_classes=10):
    model = Sequential(
        Conv2d(in_channels=1, out_channels=8, kernel_size=3, stride=1, padding=1),
        ReLU(),
        MaxPool2d(kernel_size=2, stride=2),

        Conv2d(in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1),
        ReLU(),
        MaxPool2d(kernel_size=2, stride=2),

        Flatten(),

        Linear(in_features=16 * 7 * 7, out_features=128),
        ReLU(),

        Linear(in_features=128, out_features=num_classes),
    )
    return model