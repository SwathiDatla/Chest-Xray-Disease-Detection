from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

dataset = datasets.ImageFolder(
    root="data/chest_xray/train",
    transform=transform
)

print("Classes:", dataset.classes)
print("Total images:", len(dataset))
