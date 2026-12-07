"""Train (stochastic augmentation) vs. eval (deterministic) image transforms.

Vertical flip is deliberately omitted: unlike e.g. satellite imagery, a
leaf's up/down orientation is visually meaningful in most of these photos.
Color jitter is kept restrained since disease-relevant color is important
(see CLAUDE.md §6 / README.md §5).
"""

from torchvision import transforms

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def train_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transform(
    image_size: int = IMAGE_SIZE, mean: list[float] = IMAGENET_MEAN, std: list[float] = IMAGENET_STD
) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
